"""
Keeps the base locked while the arm works, and drives it only to a pose from which the
arm alone gets the hand to its goal, through free space it reaches from there.
"""
from __future__ import annotations

import itertools
import os
from dataclasses import dataclass, field
from enum import Enum

import numba
import numpy as np

import arm_reach
import avoidance
import run
from arm_reach import ArmReach
from arm_room import ArmRoom, arm_points
from fast_field import FastGeodesicField
from free_space_task import FreeSpaceCartesianPosition
from geodesic_field import fast_sweep, upwind_gradient
from krrood.symbolic_math.symbolic_math import FloatVariable
from krrood_spatial_math.spatial_types import Point3, Vector3
from run import HARD, SOFT, base_of, point, tip_of
from whole_body import BODY_HEIGHT, CARRY, PathGuide

SPACING = 0.05
BODY_RADIUS = 0.40
YAWS = arm_reach.YAWS
TURN_COST = float(os.environ.get("STAND_TURN", 0.3))
"""Metres of driving a radian of turning counts as."""

USE_ROOM = os.environ.get("STAND_ROOM", "1") == "1"
"""Whether poses are judged by the room the whole arm has on its way."""
ROOM_WANTED = float(os.environ.get("STAND_ROOM_WANTED", 0.08))
"""More room than this, in metres, is not worth driving for."""
ROOM_COST = float(os.environ.get("STAND_ROOM_COST", 20.0))
"""Metres of driving a missing metre of room counts as."""
DRIVE_COST = 0.3
"""Metres that driving at all counts as, so that the base does not move for little."""
MAXIMUM_ROOMS = 150
"""For how many poses the room is computed at most, which takes about 50 ms each."""
UNLOCK = os.environ.get("STAND_UNLOCK", "never")
"""When the base is free while reaching: never, stuck, past (the obstacles), both."""
STUCK_TICKS = 15

STAND_MARGIN = 0.05
"""How much further than needed for driving a pose to stand in is from obstacles."""
FAILED_DISTANCE, FAILED_TURN = 0.3, 0.6
"""How close to a pose that did not work others are not tried, in metres and radians."""


# %% whether the arm gets there from a pose


class Check(Enum):
    """How much has to speak for a pose, from the most to the least."""

    STRICT = "strict"
    """The hand gets there with a margin, and the whole arm fits where it ends."""
    HAND = "hand"
    """The hand gets there with a margin."""
    LOOSE = "loose"
    """The hand gets there."""


@numba.njit(cache=True)
def _in_reach(x, y, z, bx, by, c, s, reach, low, h):
    dx, dy = x - bx, y - by
    i = int(round((c * dx + s * dy - low[0]) / h))
    j = int(round((-s * dx + c * dy - low[1]) / h))
    k = int(round((z - low[2]) / h))
    if i < 0 or j < 0 or k < 0 or i >= reach.shape[0] or j >= reach.shape[1] or k >= reach.shape[2]:
        return False
    return reach[i, j, k]


@numba.njit(cache=True)
def connects(free, lower, h, reach, reach_low, reach_h, bx, by, yaw, goal, start, visited, stamp, stack):
    """Whether the hand gets from start to goal (cells) through free cells in reach."""
    c, s = np.cos(yaw), np.sin(yaw)
    nx, ny, nz = free.shape

    def ok(i, j, k):
        return free[i, j, k] and _in_reach(lower[0] + h * i, lower[1] + h * j, lower[2] + h * k,
                                           bx, by, c, s, reach, reach_low, reach_h)
    if not ok(goal[0], goal[1], goal[2]):
        return False
    top = 0
    stack[0] = (goal[0] * ny + goal[1]) * nz + goal[2]
    visited[goal[0], goal[1], goal[2]] = stamp
    while top >= 0:
        cell = stack[top]
        top -= 1
        k = cell % nz
        j = (cell // nz) % ny
        i = cell // (ny * nz)
        # the start itself may be just outside of the reachable cells
        if abs(i - start[0]) <= 2 and abs(j - start[1]) <= 2 and abs(k - start[2]) <= 2:
            return True
        for axis in range(3):
            for step in (-1, 1):
                a, b, d = i + step * (axis == 0), j + step * (axis == 1), k + step * (axis == 2)
                if a < 0 or b < 0 or d < 0 or a >= nx or b >= ny or d >= nz or visited[a, b, d] == stamp:
                    continue
                visited[a, b, d] = stamp
                if ok(a, b, d):
                    top += 1
                    stack[top] = (a * ny + b) * nz + d
    return False


# %% where the base can be


@dataclass(kw_only=True)
class BaseMap:
    """The places the column around the base fits in, and how far apart they are."""

    boxes: list
    lower: np.ndarray
    upper: np.ndarray
    soft: float = 0.10

    def __post_init__(self):
        self.lower, self.upper = np.asarray(self.lower[:2], float), np.asarray(self.upper[:2], float)
        shape = np.ceil((self.upper - self.lower) / SPACING).astype(int) + 1
        axes = [self.lower[a] + SPACING * np.arange(shape[a]) for a in range(2)]
        X, Y = np.meshgrid(*axes, indexing="ij")
        self.clearance = np.full(shape, np.inf)
        corners_of_unit = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) / 2
        for box in self.boxes:
            corners = (corners_of_unit * box.size) @ box.root_T_box[:3, :3].T + box.root_T_box[:3, 3]
            low, high = corners.min(0), corners.max(0)
            if low[2] > BODY_HEIGHT or high[2] < 0.03:
                continue
            dx = np.maximum(np.maximum(low[0] - X, X - high[0]), 0)
            dy = np.maximum(np.maximum(low[1] - Y, Y - high[1]), 0)
            self.clearance = np.minimum(self.clearance, np.hypot(dx, dy))
        self.free = self.clearance > BODY_RADIUS

    def cell(self, p):
        return tuple(np.clip(np.round((np.asarray(p)[:2] - self.lower) / SPACING).astype(int), 0, np.array(self.free.shape) - 1))

    def position(self, cell):
        return self.lower + SPACING * np.asarray(cell)

    def cost_to(self, p):
        """:return: The driving cost between `p` and every cell, infinite where it does not fit."""
        seed = np.zeros(self.free.shape, bool)
        seed[self.cell(p)] = True
        u = np.where(seed, 0.0, np.inf)[:, :, None]
        speed = np.clip((self.clearance - BODY_RADIUS) / self.soft, 0.3, 1.0)[:, :, None]
        free = self.free.copy()
        # the base may stand closer to an obstacle than it would be driven
        distance = np.hypot(*np.meshgrid(*[np.arange(n) - c for n, c in zip(seed.shape, self.cell(p))], indexing="ij"))
        free |= (distance * SPACING < 0.15) & (self.clearance > BODY_RADIUS - 0.1)
        fast_sweep(u, (seed | ~free)[:, :, None], 1.0 / speed, SPACING, 1e-6, 100)
        return u[:, :, 0], upwind_gradient(u, SPACING)[:, :, 0, :2]


@dataclass(kw_only=True)
class StandChooser:
    """Picks the cheapest pose of the base from which the arm alone reaches the goal."""

    hand: FastGeodesicField
    base_map: BaseMap
    reach: ArmReach
    checks_arm: bool = True
    room: ArmRoom | None = None
    checked: int = field(default=0, init=False)
    rooms_computed: int = field(default=0, init=False)

    def __post_init__(self):
        shape = self.hand.free.shape
        self.visited = np.zeros(shape, np.int32)
        self.stack = np.zeros(int(np.prod(shape)), np.int64)
        self.stamp = 0
        self.goal = self._hand_cell(self.hand.goal)

    def _hand_cell(self, p):
        return np.clip(np.round((np.asarray(p) - self.hand.lower) / self.hand.spacing).astype(int), 0, np.array(self.hand.free.shape) - 1)

    def works_from(self, x, y, yaw, hand_start, check=Check.STRICT):
        """Whether the hand gets to the goal from there, and the whole arm fits where it ends."""
        return self._hand_gets_there(x, y, yaw, hand_start, check is Check.LOOSE) and (
            not self.checks_arm or check is not Check.STRICT
            or self.reach.arm_fits(self.hand.boxes, (x, y, yaw), self.hand.goal))

    def _hand_gets_there(self, x, y, yaw, hand_start, loose):
        self.stamp += 1
        self.checked += 1
        return bool(connects(self.hand.free, np.asarray(self.hand.lower, float), self.hand.spacing, self.reach.cells(yaw, loose),
                             arm_reach.LOWER, arm_reach.SPACING, x, y, yaw, self.goal, self._hand_cell(hand_start),
                             self.visited, self.stamp, self.stack))

    def carry_position(self, x, y, yaw):
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([x + c * CARRY[0] - s * CARRY[1], y + s * CARRY[0] + c * CARRY[1], CARRY[2]])

    def cost_of_room(self, pose, starts=None):
        """:return: What the room of the arm at a pose costs, infinite if it does not get there."""
        self.rooms_computed += 1
        room = self.room.room(self.hand.boxes, pose, self.hand.goal, starts=starts)
        return np.inf if room < 0 else ROOM_COST * max(0.0, ROOM_WANTED - room)

    def cost_of_staying(self, pose, hand, arm):
        if not self._hand_gets_there(*pose, hand, loose=False):
            return np.inf
        return self.cost_of_room(pose, self.room.starts_near(arm))

    def choose(self, base_pose, failed=(), scale=1.0, check=Check.STRICT, below=np.inf):
        """
        :return: x, y and yaw of the pose to drive to, None if there is none. With the
            strict check, it is the best by driving and room that costs less than `below`.
        """
        best, weighs_room, computed = None, check is Check.STRICT and self.room is not None, 0
        cost, _ = self.base_map.cost_to(base_pose)
        candidates = np.argwhere(np.isfinite(cost) & (self.base_map.clearance > BODY_RADIUS + STAND_MARGIN))
        candidates = candidates[(candidates % 2 == 0).all(1)]
        positions = self.base_map.lower + SPACING * candidates
        # the arm reaches at most this far, so most places need no closer look
        near = np.linalg.norm(positions - self.hand.goal[:2], axis=1) < 1.3
        candidates, positions = candidates[near], positions[near]
        if len(candidates) == 0:
            return None
        drive = cost[tuple(candidates.T)]
        turn = np.abs((YAWS[None] - base_pose[2] + np.pi) % (2 * np.pi) - np.pi)
        total = drive[:, None] + TURN_COST * turn
        for index in np.argsort(total, axis=None):
            n, m = np.unravel_index(index, total.shape)
            (x, y), yaw = positions[n], YAWS[m]
            if weighs_room and (total[n, m] + DRIVE_COST >= below or computed >= MAXIMUM_ROOMS):
                break
            if any(np.hypot(x - f[0], y - f[1]) < scale * FAILED_DISTANCE and abs((yaw - f[2] + np.pi) % (2 * np.pi) - np.pi) < scale * FAILED_TURN for f in failed):
                continue
            carry = self.carry_position(x, y, yaw)
            cell = self._hand_cell(carry)
            if not self.hand.free[tuple(cell)] or np.abs(self.hand.lower + self.hand.spacing * cell - carry).max() > 0.1:
                continue
            if not weighs_room:
                if self.works_from(x, y, yaw, carry, check):
                    return np.array([x, y, yaw])
            elif self._hand_gets_there(x, y, yaw, carry, loose=False):
                computed += 1
                cost = total[n, m] + DRIVE_COST + self.cost_of_room((x, y, yaw))
                if cost < below:
                    below, best = cost, np.array([x, y, yaw])
        return best


# %% a hand field within reach


@dataclass(kw_only=True)
class ReachableField(FastGeodesicField):
    """A field that also stays where the hand gets to from one pose of the base."""

    base_pose: np.ndarray
    reach: ArmReach

    def _solve(self, points):
        self.in_reach = self._within_reach(points)
        self.free = self.free & self.in_reach
        super()._solve(points)
        if not self.reachable.any():
            # its costs would be infinite, and so would the target of the hand
            raise ValueError("the goal is out of reach")

    def _within_reach(self, points):
        x, y, yaw = self.base_pose
        c, s = np.cos(yaw), np.sin(yaw)
        dx, dy = points[..., 0] - x, points[..., 1] - y
        local = np.stack([c * dx + s * dy, -s * dx + c * dy, points[..., 2]], -1)
        cells = self.reach.cells(yaw, loose=True)
        index = np.round((local - arm_reach.LOWER) / arm_reach.SPACING).astype(int)
        inside = ((index >= 0) & (index < cells.shape)).all(-1)
        index = np.where(inside[..., None], index, 0)
        return inside & cells[tuple(np.moveaxis(index, -1, 0))]

    def straight_line_is_free(self, x):
        n = max(2, int(np.linalg.norm(self.goal - x) / (self.spacing / 2)) + 1)
        return bool(self._within_reach(np.linspace(x, self.goal, n)).all()) and super().straight_line_is_free(x)


# %% the task


class Mode(Enum):
    ARM = "arm"
    """The base is locked and the hand follows its field to the goal."""
    RETRACT = "retract"
    """The base is locked and the hand goes back to where it waits while driving."""
    DRIVE = "drive"
    """The base drives and the hand waits next to it."""


@dataclass(eq=False, repr=False, kw_only=True)
class StandAndReach(FreeSpaceCartesianPosition):
    """Reaches with a locked base, after driving to a pose where that works if needed."""

    chooser: StandChooser
    make_field: object
    """Makes the field of the hand to a goal, for a pose of the base."""
    make_guide: object = staticmethod(lambda hand_field: hand_field)
    """Turns the field of the hand into what it follows."""
    patience_ticks: int = 60
    """Reaching from a pose is given up after this many ticks without getting closer."""
    drive_patience_ticks: int = 20
    """Driving ends after this many ticks without getting closer."""
    maximum_attempts: int = 5
    mode: Mode = field(default=Mode.ARM, init=False)
    stand: np.ndarray | None = field(default=None, init=False)
    failed: list = field(default_factory=list, init=False)
    log: list = field(default_factory=list, init=False)
    events: list = field(default_factory=list, init=False)
    best: float = field(default=np.inf, init=False)
    ticks_without_progress: int = field(default=0, init=False)
    started: bool = field(default=False, init=False)
    gave_up: bool = field(default=False, init=False)
    """Whether there is no pose left to try, so the arm gets as close as it can."""
    last_target: np.ndarray | None = field(default=None, init=False)
    is_base_free: bool = field(default=False, init=False)
    """Whether the base may help the arm while reaching."""

    def set_up(self):
        super().set_up()
        data = self.context.float_variable_data
        self.base_target = Point3.create_with_variables("base_target")
        self.base_target.reference_frame = self.kinematic_chain.root
        self.heading = Vector3.create_with_variables("base_heading")
        self.heading.reference_frame = self.kinematic_chain.root
        self.drive_weight = FloatVariable("drive_weight")
        self.is_locked = FloatVariable("base_is_locked")
        for expression, value in ((self.base_target, np.zeros(3)), (self.heading, np.array([1.0, 0, 0])),
                                  (self.drive_weight, 0.0), (self.is_locked, 1.0)):
            data.register_expression(expression=expression)
            data.set_value(expression=expression, value=value)

    def build_artifacts(self):
        artifacts = super().build_artifacts()
        world = self.context.world
        base = world.get_body_by_name("base_footprint")
        root_T_base = world.compose_forward_kinematics_expression(world.root, base)
        artifacts.geometry.add_point_goal_constraints(
            frame_P_current=root_T_base.position, frame_P_goal=self.base_target,
            cruise_velocity=self.cruise_velocity, quadratic_weight=self.drive_weight * self.weight, name="drive")
        artifacts.geometry.add_vector_goal_constraints(
            frame_V_current=root_T_base @ Vector3(1, 0, 0, reference_frame=base), frame_V_goal=self.heading,
            cruise_velocity=0.8, quadratic_weight=self.drive_weight * self.weight, name="heading")
        for dof in base.parent_connection.active_dofs:
            artifacts.constraints.add_degree_of_freedom_lock(degree_of_freedom=dof, is_active=self.is_locked > 0.5)
        return artifacts

    @property
    def driving(self):
        return self.mode is Mode.DRIVE

    def _base_pose(self):
        b = base_of(self.context.world)
        return np.array([b[0, 3], b[1, 3], np.arctan2(b[1, 0], b[0, 0])])

    def _enter(self, mode):
        self.smoothed = avoidance.SmoothedDirection(avoidance.FIELD_SMOOTHING)
        self.mode, self.best, self.ticks_without_progress, self.is_base_free = mode, np.inf, 0, False
        self.events.append((mode.value, *self._base_pose().round(2).tolist()))

    def _start_reaching(self):
        pose = self._base_pose()
        try:
            hand_field = self.make_field(self.chooser.hand.goal, pose)
        except ValueError:
            # out of reach from here, so the arm gets as close as it can
            hand_field = self.chooser.hand
        self.geodesic_field = self.make_guide(hand_field)
        self._enter(Mode.ARM)

    def _find_stand(self, below=np.inf):
        """
        Drives to the next pose that should work, or keeps reaching if there is none.
        With `below`, only to a pose that costs less.
        """
        stand = None
        if below < np.inf:
            stand = self.chooser.choose(self._base_pose(), below=below)
            if stand is None:
                self._start_reaching()
                return
            self.events.append(("chosen", "better than staying", 1.0))
            self._drive_to(stand)
            return
        if len(self.failed) < self.maximum_attempts:
            # closer to the poses that did not work only if there is nothing further away
            # and with a looser check only if there is nothing better anywhere
            for check, scale in itertools.product(Check, (1.0, 0.5) if self.failed else (1.0,)):
                stand = self.chooser.choose(self._base_pose(), self.failed, scale, check)
                if stand is not None:
                    self.events.append(("chosen", check.value, scale))
                    break
        if stand is None:
            self.events.append(("no stand",))
            self.gave_up = True
            self._start_reaching()
            return
        self._drive_to(stand)

    def _drive_to(self, stand):
        self.stand = stand
        self.cost_to_stand, self.drive_gradient = self.chooser.base_map.cost_to(stand)
        self._start_retracting()

    def _start_retracting(self):
        x, y, yaw = self._base_pose()
        carry = self.chooser.carry_position(x, y, yaw)
        try:
            self.retract_field = self.make_field(carry, None)
        except ValueError:
            # there is no room for the hand there, so it goes as it is
            self._enter(Mode.DRIVE)
            return
        self._enter(Mode.RETRACT)

    def _has_stalled(self, value, progress, patience=None):
        self.ticks_without_progress += 1
        if value < self.best - progress:
            self.best, self.ticks_without_progress = value, 0
        return self.ticks_without_progress > (self.patience_ticks if patience is None else patience)

    def on_tick(self):
        hand = tip_of(self.context.world)
        pose = self._base_pose()
        if not self.started:
            self.started = True
            if self.chooser.room is not None:
                world = self.context.world
                staying = self.chooser.cost_of_staying(pose, hand, arm_points(world, self.kinematic_chain.tip))
                self._find_stand(below=staying)
            elif self.chooser.works_from(*pose, hand):
                self._start_reaching()
            else:
                self._find_stand()
        target = getattr(self, f"_{self.mode.value}")(hand, pose)
        self.last_target = target
        data = self.context.float_variable_data
        data.set_value(expression=self.root_P_target, value=target)
        data.set_value(expression=self.is_locked, value=0.0 if self.driving or self.is_base_free else 1.0)
        data.set_value(expression=self.drive_weight, value=1.0 if self.driving else 0.0)
        self.log.append((self.driving, len(self.failed)))
        return None

    def _may_base_help(self, hand):
        """
        Not earlier, because the hand would pull the base to where it is now, which can
        be the wrong side of an obstacle.
        """
        is_stuck = UNLOCK in ("stuck", "both") and self.ticks_without_progress > STUCK_TICKS
        return is_stuck or UNLOCK in ("past", "both") and self.chooser.hand.straight_line_is_free(hand)

    def _arm(self, hand, pose):
        direction, cost = self.geodesic_field.lookup(hand)
        if not self.gave_up and cost > 0.01 and self._has_stalled(cost, 0.01):
            self.failed.append(pose)
            self._find_stand()
            return hand
        if not self.is_base_free and self._may_base_help(hand):
            self.is_base_free = True
            self.events.append(("free base", *pose.round(2).tolist()))
        return hand + self.smoothed(direction, cost) * cost

    def _retract(self, hand, pose):
        direction, cost = self.retract_field.lookup(hand)
        if cost < 0.10 or self._has_stalled(cost, 0.02):
            self._enter(Mode.DRIVE)
        return hand + self.smoothed(direction, cost) * cost

    def _drive(self, hand, pose):
        x, y, yaw = self.stand
        distance = np.hypot(x - pose[0], y - pose[1])
        turn = abs((yaw - pose[2] + np.pi) % (2 * np.pi) - np.pi)
        cell = self.chooser.base_map.cell(pose)
        remaining = self.cost_to_stand[cell] if distance > 0.15 and np.isfinite(self.cost_to_stand[cell]) else distance
        arrived = distance < 0.02 and turn < 0.03
        if arrived or self._has_stalled(remaining + TURN_COST * turn, 0.02, self.drive_patience_ticks):
            # obstacles may keep the base from getting all the way, which is no problem
            # if the arm gets there from where the base is
            if not self.chooser.works_from(*pose, hand, Check.LOOSE):
                self.failed.append(self.stand)
                self._find_stand()
                return hand
            self._start_reaching()
            return hand
        target = np.array([x, y, 0.0])
        if distance > 0.15:
            gradient = self.drive_gradient[cell]
            norm = np.linalg.norm(gradient)
            if norm > 1e-6:
                target[:2] = pose[:2] - gradient / norm * distance
        data = self.context.float_variable_data
        data.set_value(expression=self.base_target, value=target)
        data.set_value(expression=self.heading, value=np.array([np.cos(yaw), np.sin(yaw), 0.0]))
        return self.chooser.carry_position(*pose)


ROOM = {}
REACH = {}
"""The reach of the arm, with the hand free and held. It only depends on the robot."""


def reach_of(world, tip, hold):
    if hold not in REACH:
        REACH[hold] = ArmReach.of(world, tip, hold=hold)
    return REACH[hold]


def room_of(world, tip, hold):
    if hold not in ROOM:
        ROOM[hold] = ArmRoom.of(world, tip, hold=hold)
    return ROOM[hold]


def stand_and_reach(*, world, chain, goal, boxes, lower, upper, make_guide=lambda hand_field: hand_field, **_):
    common = dict(boxes=boxes, lower=lower, upper=upper, spacing=SPACING, hard_clearance=HARD, soft_clearance=SOFT)
    reach = reach_of(world, chain.tip, run.HOLD)
    hand = FastGeodesicField(goal=goal, **common)
    margin = np.array([0.5, 0.0])
    base_map = BaseMap(boxes=boxes, lower=np.asarray(lower[:2]) - margin, upper=upper)

    def make_field(goal_point, base_pose):
        if base_pose is None:
            return FastGeodesicField(goal=goal_point, **common)
        return ReachableField(goal=goal_point, base_pose=base_pose, reach=reach, **common)

    task = StandAndReach(kinematic_chain=chain, goal_point=point(world, goal), geodesic_field=hand,
                         chooser=StandChooser(hand=hand, base_map=base_map, reach=reach, room=room_of(world, chain.tip, run.HOLD) if USE_ROOM else None,
                                              checks_arm=os.environ.get('STAND_ARM', '1') == '1'), make_field=make_field, make_guide=make_guide)

    def target(x):
        return task.last_target
    return [task], None, target


def stand_trace(**arguments):
    """The same base, but the hand follows a path traced through its field each time it starts to reach."""
    goal = arguments["goal"]
    return stand_and_reach(**arguments, make_guide=lambda hand_field: PathGuide(hand_field.trace, goal))


def stand_gcs(*, world, goal, **arguments):
    """The same base, but the hand follows a shortened path of the graph of convex sets."""
    from methods_extra import short_gcs_path
    return stand_and_reach(world=world, goal=goal, **arguments, make_guide=lambda hand_field: PathGuide(
        lambda x: short_gcs_path(world, x, goal), goal))
