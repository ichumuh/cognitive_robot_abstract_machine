"""A live field for the hand, with a second one that brings the base to where the arm reaches."""
from __future__ import annotations
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import distance_transform_edt

from fast_field import FastGeodesicField
from free_space_task import FreeSpaceCartesianPosition
from geodesic_field import fast_sweep, upwind_gradient
from krrood.symbolic_math.symbolic_math import FloatVariable
from krrood_spatial_math.spatial_types import Point3, Vector3
from run import HARD, SOFT, base_of, point

import os
BODY_RADIUS, BODY_HEIGHT = float(os.environ.get('WB_RADIUS', 0.40)), 1.35
"""The column around the base center that holds the base, the torso and the shoulders."""
ARM_LENGTH = float(os.environ.get('WB_ARM', 1.05))
"""How far along free space from the column the hand gets, below the sampled reach."""
CARRY = np.array([0.50, -0.30, 1.05])
"""Where the hand waits while the base drives, in the frame of the base."""


@dataclass(kw_only=True)
class BaseField:
    """
    Cost-to-go of the base to the closest place the goal is within reach from.

    Reach is measured along the free space of the hand, so a place on the wrong side of
    an obstacle does not count.
    """

    hand_length: FastGeodesicField
    """Length of the shortest free route of the hand to its goal."""
    arm_length: float = ARM_LENGTH
    soft: float = 0.10
    minimum_speed: float = 0.3

    def __post_init__(self):
        f = self.hand_length
        self.h, self.lower = f.spacing, f.lower[:2]
        shape = f.u.shape[:2]
        x, y = (self.lower[a] + self.h * np.arange(shape[a]) for a in range(2))
        X, Y = np.meshgrid(x, y, indexing="ij")
        clearance = np.full(shape, np.inf)
        for box in f.boxes:
            corners = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * box.size / 2
            corners = corners @ box.root_T_box[:3, :3].T + box.root_T_box[:3, 3]
            low, high = corners.min(0), corners.max(0)
            if low[2] > BODY_HEIGHT or high[2] < 0.03:
                continue
            dx = np.maximum(np.maximum(low[0] - X, X - high[0]), 0)
            dy = np.maximum(np.maximum(low[1] - Y, Y - high[1]), 0)
            clearance = np.minimum(clearance, np.hypot(dx, dy))
        free = clearance > BODY_RADIUS
        heights = f.lower[2] + self.h * np.arange(f.u.shape[2])
        self.reach = f.u[:, :, (heights > 0.6) & (heights < 1.25)].min(axis=2)
        self.goal_set = free & (self.reach <= self.arm_length)
        self.possible = bool(self.goal_set.any())
        if not self.possible:
            return
        u = np.where(self.goal_set, 0.0, np.inf)[:, :, None]
        speed = np.clip((clearance - BODY_RADIUS) / self.soft, self.minimum_speed, 1.0)[:, :, None]
        fast_sweep(u, (self.goal_set | ~free)[:, :, None], 1.0 / speed, self.h, 1e-6, 100)
        self.gradient = upwind_gradient(u, self.h)[:, :, 0, :2]
        self.u = u[:, :, 0]
        self.reachable = np.isfinite(self.u)
        self.nearest = distance_transform_edt(~self.reachable, return_distances=False, return_indices=True)

    def lookup(self, p):
        """:return: The unit direction to drive in from `p` and the cost to go."""
        c = np.clip((np.asarray(p) - self.lower) / self.h, 0, np.array(self.u.shape) - 1.000001)
        base = np.floor(c).astype(int)
        t = c - base
        direction, value, total = np.zeros(2), 0.0, 0.0
        for corner in np.ndindex(2, 2):
            index = tuple(base + corner)
            if not self.reachable[index]:
                continue
            w = float(np.prod(np.where(corner, t, 1 - t)))
            g = self.gradient[index]
            n = np.linalg.norm(g)
            direction -= w * g / n if n > 0 else 0
            value += w * self.u[index]
            total += w
        if total < 1e-6:
            nearest = self.nearest[(slice(None), *np.round(c).astype(int))]
            error = self.lower + self.h * nearest - p
            distance = np.linalg.norm(error)
            return error / max(distance, 1e-9), float(distance + self.u[tuple(nearest)])
        n = np.linalg.norm(direction)
        return (direction / n if n > 1e-6 else np.zeros(2)), value / total


@dataclass(eq=False, repr=False, kw_only=True)
class WholeBodyField(FreeSpaceCartesianPosition):
    """
    Follows the hand's field once the goal is within reach, and before that drives the
    base by its own field while the hand waits next to the body.
    """

    base_field: BaseField
    start_driving: float = float(os.environ.get('WB_START', 0.80))
    restart_growth: float = float(os.environ.get('WB_GROWTH', 2.0))
    """How much harder it gets to drive again each time, against switching forever."""
    stop_driving: float = 0.05
    restart_driving: float = 0.70
    """How much the cost has to grow after driving ended to drive again, such as by a push."""
    patience_ticks: int = 60
    """Driving is given up after this many ticks without getting 5 cm closer."""
    anchor: float = float(os.environ.get('WB_ANCHOR', 0.1))
    """How strongly the base is held where driving ended."""
    driving: bool = field(default=False, init=False)
    released_cost: float | None = field(default=None, init=False)
    best_cost: float = field(default=np.inf, init=False)
    ticks_without_progress: int = field(default=0, init=False)
    anchor_pose: np.ndarray | None = field(default=None, init=False)
    log: list = field(default_factory=list, init=False)
    locks_base: bool = False
    """Whether the base is locked in the QP while it is not driven, instead of held."""

    def set_up(self):
        super().set_up()
        data = self.context.float_variable_data
        self.lock_variable = FloatVariable("base_is_locked")
        data.register_expression(expression=self.lock_variable)
        data.set_value(expression=self.lock_variable, value=0.0)
        self.base_target = Point3.create_with_variables("base_target")
        self.base_target.reference_frame = self.kinematic_chain.root
        self.heading = Vector3.create_with_variables("base_heading")
        self.heading.reference_frame = self.kinematic_chain.root
        self.drive_weight = FloatVariable("drive_weight")
        for expression, value in ((self.base_target, np.zeros(3)), (self.heading, np.array([1.0, 0, 0])), (self.drive_weight, 0.0)):
            data.register_expression(expression=expression)
            data.set_value(expression=expression, value=value)

    def build_artifacts(self):
        artifacts = super().build_artifacts()
        world = self.context.world
        root_T_base = world.compose_forward_kinematics_expression(world.root, world.get_body_by_name("base_footprint"))
        artifacts.geometry.add_point_goal_constraints(
            frame_P_current=root_T_base.position, frame_P_goal=self.base_target,
            cruise_velocity=self.cruise_velocity, quadratic_weight=self.drive_weight * self.weight, name="drive")
        artifacts.geometry.add_vector_goal_constraints(
            frame_V_current=root_T_base @ Vector3(1, 0, 0, reference_frame=world.get_body_by_name("base_footprint")),
            frame_V_goal=self.heading, cruise_velocity=0.8,
            quadratic_weight=self.drive_weight * self.weight, name="heading")
        if self.locks_base:
            for dof in world.get_body_by_name("base_footprint").parent_connection.active_dofs:
                artifacts.constraints.add_degree_of_freedom_lock(
                    degree_of_freedom=dof, is_active=self.lock_variable > 0.5)
        return artifacts

    def _update_mode(self, cost, base):
        if not self.driving:
            limit = self.start_driving if self.released_cost is None else self.released_cost + self.restart_driving
            if cost > limit:
                if self.released_cost is not None:
                    self.restart_driving *= self.restart_growth
                self.driving, self.best_cost, self.ticks_without_progress = True, cost, 0
            return
        self.ticks_without_progress += 1
        if cost < self.best_cost - 0.05:
            self.best_cost, self.ticks_without_progress = cost, 0
        if cost < self.stop_driving or self.ticks_without_progress > self.patience_ticks:
            self.driving, self.released_cost, self.anchor_pose = False, cost, base.copy()

    def on_tick(self):
        data, world = self.context.float_variable_data, self.context.world
        if self.base_field.possible:
            base = base_of(world)
            direction, cost = self.base_field.lookup(base[:2, 3])
            self._update_mode(cost, base)
            self.log.append((self.driving, cost))
        data.set_value(expression=self.lock_variable, value=0.0 if self.driving else 1.0)
        if not self.driving:
            anchored = self.anchor > 0 and self.anchor_pose is not None
            if anchored:
                data.set_value(expression=self.base_target, value=self.anchor_pose[:3, 3])
                data.set_value(expression=self.heading, value=self.anchor_pose[:3, 0])
                # fades out at the goal, where it would leave a constant error
                remaining = np.linalg.norm(self.geodesic_field.goal - world.transform(
                    self.kinematic_chain.tip.global_pose, world.root).to_np()[:3, 3])
                fade = float(np.clip((remaining - 0.05) / 0.25, 0.0, 1.0))
            data.set_value(expression=self.drive_weight, value=self.anchor * fade if anchored else 0.0)
            return super().on_tick()
        position = base[:3, 3].copy()
        target = position + np.append(direction * cost, 0.0)
        to_goal = np.append(self.geodesic_field.goal[:2] - position[:2], 0.0)
        data.set_value(expression=self.base_target, value=target)
        data.set_value(expression=self.heading, value=to_goal / max(np.linalg.norm(to_goal), 1e-6))
        data.set_value(expression=self.drive_weight, value=1.0)
        data.set_value(expression=self.root_P_target, value=(base @ np.append(CARRY, 1.0))[:3])
        return None


def whole_body_locked(**arguments):
    """The same, but the base is locked in the QP while it is not driven."""
    nodes, path, target = whole_body(**arguments)
    nodes[0].locks_base, nodes[0].anchor = True, 0.0
    return nodes, path, target


def whole_body(*, world, chain, goal, boxes, lower, upper, **_):
    arguments = dict(boxes=boxes, lower=lower, upper=upper, goal=goal, spacing=0.05, hard_clearance=HARD)
    hand = FastGeodesicField(soft_clearance=SOFT, **arguments)
    base = BaseField(hand_length=FastGeodesicField(soft_clearance=HARD + 1e-3, **arguments))
    task = WholeBodyField(kinematic_chain=chain, goal_point=point(world, goal), geodesic_field=hand, base_field=base)

    def target(x):
        if task.driving:
            return (base_of(world) @ np.append(CARRY, 1.0))[:3]
        direction, cost = task.geodesic_field.lookup(x)
        return x + direction * cost
    return [task], None, target


class PathGuide:
    """Follows a path behind the interface of a field, planned where it is first asked."""

    def __init__(self, plan, goal):
        self.plan, self.goal, self.path, self.index = plan, np.asarray(goal, float), None, 0

    def reset(self):
        self.path = None

    def lookup(self, x):
        from run import densify
        if self.path is None:
            try:
                path = self.plan(x)
            except Exception:
                path = None
            self.path = densify(np.array([x, self.goal]) if path is None else path)
            self.index = 0
        self.index += int(np.argmin(np.linalg.norm(self.path[self.index:] - x, axis=1)))
        ahead = self.path[min(self.index + 5, len(self.path) - 1)]
        direction = ahead - x
        n = np.linalg.norm(direction)
        remaining = np.linalg.norm(np.diff(self.path[self.index:], axis=0), axis=1).sum()
        # never less than the way to the point ahead, so that the end is reached exactly
        return direction / max(n, 1e-9), float(n if ahead is self.path[-1] or self.index + 5 >= len(self.path) - 1 else max(n, remaining))


@dataclass(eq=False, repr=False, kw_only=True)
class WholeBodyPath(WholeBodyField):
    """The same base guidance, but the hand follows a path planned when driving ended."""

    def on_tick(self):
        before = self.driving
        result = super().on_tick()
        if before and not self.driving:
            self.geodesic_field.reset()
        elif self.driving:
            self.geodesic_field.reset()
        return result


def whole_body_gcs(*, world, chain, goal, boxes, lower, upper, **_):
    from methods_extra import short_gcs_path
    arguments = dict(boxes=boxes, lower=lower, upper=upper, goal=goal, spacing=0.05, hard_clearance=HARD)
    base = BaseField(hand_length=FastGeodesicField(soft_clearance=HARD + 1e-3, **arguments))
    task = WholeBodyPath(kinematic_chain=chain, goal_point=point(world, goal), base_field=base,
                         geodesic_field=PathGuide(lambda x: short_gcs_path(world, x, goal), goal))
    return [task], None, None


@dataclass(eq=False, repr=False, kw_only=True)
class RefreshingWholeBodyField(WholeBodyField):
    """Computes both fields again for the current world."""

    make_fields: object
    refresh_ticks: int = 10
    tick_count: int = field(default=0, init=False)
    failures: int = field(default=0, init=False)

    def on_tick(self):
        self.tick_count += 1
        if self.tick_count % self.refresh_ticks == 0:
            try:
                self.geodesic_field, self.base_field = self.make_fields()
            except (ValueError, RuntimeError):
                # the goal is blocked right now, so the last fields are kept
                self.failures += 1
        return super().on_tick()


def whole_body_refresh(*, world, chain, goal, lower, upper, **_):
    from methods_extra import current_boxes

    def make_fields():
        arguments = dict(boxes=current_boxes(world), lower=lower, upper=upper, goal=goal, spacing=0.05, hard_clearance=HARD)
        return (FastGeodesicField(soft_clearance=SOFT, **arguments),
                BaseField(hand_length=FastGeodesicField(soft_clearance=HARD + 1e-3, **arguments)))

    hand, base = make_fields()
    task = RefreshingWholeBodyField(kinematic_chain=chain, goal_point=point(world, goal), geodesic_field=hand,
                                    base_field=base, make_fields=make_fields)

    def target(x):
        if task.driving:
            return (base_of(world) @ np.append(CARRY, 1.0))[:3]
        direction, cost = task.geodesic_field.lookup(x)
        return x + direction * cost
    return [task], None, target


def whole_body_trace(*, world, chain, goal, boxes, lower, upper, **_):
    """The same base guidance, but the hand follows a path traced once through its field."""
    arguments = dict(boxes=boxes, lower=lower, upper=upper, goal=goal, spacing=0.05, hard_clearance=HARD)
    hand = FastGeodesicField(soft_clearance=SOFT, **arguments)
    base = BaseField(hand_length=FastGeodesicField(soft_clearance=HARD + 1e-3, **arguments))
    task = WholeBodyPath(kinematic_chain=chain, goal_point=point(world, goal), base_field=base,
                         geodesic_field=PathGuide(hand.trace, goal))
    return [task], None, None
