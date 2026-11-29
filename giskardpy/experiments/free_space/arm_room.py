"""
How much room the whole arm has on its way to a goal, seen from one pose of the base.

Arm poses are sampled once at the current height of the torso, which is too slow to help,
and linked to those that are close in space. For a pose of the base, the links give the
way to the goal on which the arm keeps furthest from the boxes. This only judges the
pose of the base. The arm does not follow that way.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from pathlib import Path

import numba
import numpy as np
from scipy.spatial import cKDTree

from arm_reach import FLEX, LINKS, TOOL_OFFSET, ArmReach

FILE = Path(__file__).with_name("arm_room_samples.npz")
ALONG = np.array([0.35, 0.7, 1.0])
LINK_RADII = np.array([0.08, 0.08, 0.08, 0.07, 0.07, 0.07, 0.06, 0.06])
"""The size of the arm around the points its distance is measured at, see `points_along`."""


def sample(world, tip, count=150_000, seed=1, closest=0.01):
    """:return: The shoulder, elbow, wrist and hand of arm poses without self-collisions."""
    from krrood.symbolic_math.symbolic_math import VariableParameters
    from scenes import START
    base = world.get_body_by_name("base_footprint")
    root = world.compute_forward_kinematics_np(world.root, base)
    frames = [world.get_body_by_name(name) for name in LINKS] + [tip]
    keys = world.state.keys()
    columns = []
    for d in [world.get_connection_by_name(j).dof for j in START if j.startswith("r_")]:
        low, high = d.limits.lower.position, d.limits.upper.position
        low, high = (-np.pi, np.pi) if low is None else (low, high)
        pad = 0.03 * (high - low)
        columns.append((keys.index(d.id), low + pad, high - pad))
    rng = np.random.default_rng(seed)
    before, points = np.array(world.state.positions), []
    world.collision_manager.update_collision_matrix()
    for _ in range(count):
        for index, low, high in columns:
            world.state.positions[index] = rng.uniform(low, high)
        world.notify_state_change()
        if any(c.distance < closest for c in world.collision_manager.compute_collisions().contacts):
            continue
        points.append([(np.linalg.inv(root) @ world.compute_forward_kinematics_np(world.root, f))[:3, 3] for f in frames])
    world.state.positions[:] = before
    world.notify_state_change()
    return np.array(points, np.float32)


def points_along(p):
    """:return: Points along the upper arm, the forearm and the hand."""
    t = ALONG[None, :, None]
    shoulder, elbow, wrist, hand = (p[:, m] for m in range(4))
    return np.concatenate([shoulder[:, None] * (1 - t) + elbow[:, None] * t, elbow[:, None] * (1 - t) + wrist[:, None] * t,
                           0.5 * (wrist + hand)[:, None], hand[:, None]], 1)


@numba.njit(cache=True, fastmath=True)
def clearances(along, radii, c, s, bx, by, rotations, translations, halves):
    """:return: For every arm pose, how far it is from the boxes."""
    out = np.empty(len(along))
    for n in range(len(along)):
        best = 1e9
        for m in range(along.shape[1]):
            x = c * along[n, m, 0] - s * along[n, m, 1] + bx
            y = s * along[n, m, 0] + c * along[n, m, 1] + by
            z = along[n, m, 2]
            for b in range(len(halves)):
                outside, inside = 0.0, -1e9
                for a in range(3):
                    q = abs(rotations[b, 0, a] * (x - translations[b, 0]) + rotations[b, 1, a] * (y - translations[b, 1])
                            + rotations[b, 2, a] * (z - translations[b, 2])) - halves[b, a]
                    if q > 0:
                        outside += q * q
                    inside = max(inside, q)
                d = (np.sqrt(outside) if inside > 0 else inside) - radii[m]
                best = min(best, d)
            if best < 0:
                break
        out[n] = best
    return out


@numba.njit(cache=True)
def widest_way(clearance, neighbours, starts, is_goal, least):
    """:return: The smallest clearance on the way that keeps furthest away, -1 if there is none above `least`."""
    best = np.full(len(clearance), -1.0)
    heap = [(0.0, np.int64(-1))]
    for n in starts:
        if clearance[n] > least:
            best[n] = clearance[n]
            heapq.heappush(heap, (-clearance[n], np.int64(n)))
    while len(heap):
        negative, n = heapq.heappop(heap)
        if n < 0:
            continue
        if -negative < best[n]:
            continue
        if is_goal[n]:
            return best[n]
        for m in neighbours[n]:
            if m < 0 or clearance[m] <= least:
                continue
            value = min(best[n], clearance[m])
            if value > best[m]:
                best[m] = value
                heapq.heappush(heap, (-value, np.int64(m)))
    return -1.0


@dataclass(kw_only=True)
class ArmRoom:
    points: np.ndarray
    neighbours: np.ndarray
    """The closest other poses of every pose, -1 where there is no more."""
    hold: bool
    carry: np.ndarray
    """Shoulder, elbow, wrist and hand while driving, in the frame of the base."""
    goal_radius: float = 0.08
    along: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.along = points_along(self.points).astype(np.float64)
        self.hand_tree = cKDTree(self.points[:, 3])
        self.wrist_tree = cKDTree(self.points[:, 2])
        forearms = self.points[:, 2] - self.points[:, 1]
        self.forearms = forearms / np.linalg.norm(forearms, axis=1, keepdims=True)
        self.tree = cKDTree(self.points[:, 1:].reshape(len(self.points), -1))
        distance, self.starts = self.tree.query(self.carry[1:].ravel(), k=30)
        self.start_distance = float(distance[0])

    @classmethod
    def of(cls, world, tip, *, hold, carry=None, neighbour_count=14, longest=0.30):
        if not FILE.exists():
            if carry is None:
                raise FileNotFoundError(f"run build_room.py first, it makes {FILE.name}")
            points = sample(world, tip)
            flat = points[:, 1:].reshape(len(points), -1)
            distance, index = cKDTree(flat).query(flat, k=neighbour_count + 1, workers=2)
            neighbours = np.where(distance < longest, index, -1)[:, 1:].astype(np.int32)
            np.savez_compressed(FILE, points=points, neighbours=neighbours, carry=carry)
        data = np.load(FILE)
        return cls(points=data["points"], neighbours=data["neighbours"], hold=hold, carry=data["carry"])

    def starts_near(self, arm, count=30):
        """:return: The sampled poses closest to an arm, given by its shoulder, elbow, wrist and hand."""
        return self.tree.query(arm[1:].ravel(), k=count)[1]

    def room(self, boxes, base_pose, goal, least=0.0, starts=None):
        """:return: The clearance at the tightest point of the best way to the goal, -1 without one."""
        x, y, yaw = base_pose
        c, s = np.cos(yaw), np.sin(yaw)
        local = np.array([c * (goal[0] - x) + s * (goal[1] - y), -s * (goal[0] - x) + c * (goal[1] - y), goal[2]])
        is_goal = np.zeros(len(self.points), bool)
        if self.hold:
            direction = ArmReach.held_direction(yaw)
            near = np.array(self.wrist_tree.query_ball_point(local - TOOL_OFFSET * direction, self.goal_radius), int)
            near = near[ArmReach.can_point(self.forearms[near], direction)] if len(near) else near
        else:
            near = np.array(self.hand_tree.query_ball_point(local, self.goal_radius), int)
        if len(near) == 0:
            return -1.0
        is_goal[near] = True
        radii = LINK_RADII.copy()
        if self.hold:
            # where the hand is depends on the wrist, which is not the one that was sampled
            radii = radii[:6]
        clearance = clearances(self.along[:, :len(radii)], radii, c, s, x, y, np.array([b.root_T_box[:3, :3] for b in boxes]),
                               np.array([b.root_T_box[:3, 3] for b in boxes]), np.array([b.size / 2 for b in boxes]))
        return float(widest_way(clearance, self.neighbours, np.asarray(self.starts if starts is None else starts), is_goal, least))


def arm_points(world, tip):
    """:return: Shoulder, elbow, wrist and hand as they are, in the frame of the base."""
    base = world.get_body_by_name("base_footprint")
    inverse = np.linalg.inv(world.compute_forward_kinematics_np(world.root, base))
    frames = [world.get_body_by_name(name) for name in LINKS] + [tip]
    return np.array([(inverse @ world.compute_forward_kinematics_np(world.root, f))[:3, 3] for f in frames])
