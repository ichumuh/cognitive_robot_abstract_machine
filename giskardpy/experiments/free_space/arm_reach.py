"""
Where the hand gets to while the base stands still, sampled once and kept in a file.

The last three axes of the arm of the PR2 meet in the wrist, and both roll joints turn
without limits. So a sample of the other joints can point the hand in a direction exactly
if the angle between that direction and the forearm is within the limits of the wrist
flex joint. This makes every sample useful for every orientation of the hand.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_closing, binary_erosion
from scipy.spatial import cKDTree

SAMPLES = Path(__file__).with_name("arm_reach_samples.npz")
SPACING = 0.05
LOWER, UPPER = np.array([-1.1, -1.4, 0.0]), np.array([1.4, 1.2, 2.0])
TOOL_OFFSET = 0.18
"""How far the hand is from the wrist, in the direction the hand points."""
FLEX = (0.2, 1.9)
"""The angles between hand and forearm that are used, a little within the joint limits."""
YAW_BINS = 16
YAWS = np.linspace(-np.pi, np.pi, YAW_BINS, endpoint=False)
LINKS = ("r_shoulder_lift_link", "r_elbow_flex_link", "r_wrist_flex_link")
ARM_RADIUS = 0.12
"""How far the middle of an arm link has to be from obstacles, its size and the distance kept."""


def sample_arm(world, tip, count=600_000, seed=0):
    """:return: Positions of the shoulder, elbow, wrist and hand, in the frame of the base."""
    from krrood.symbolic_math.symbolic_math import VariableParameters
    from scenes import START
    base = world.get_body_by_name("base_footprint")
    parameters = VariableParameters.from_lists(world.state.position_float_variables)
    frames = [world.get_body_by_name(name) for name in LINKS] + [tip]
    functions = [world.compose_forward_kinematics_expression(base, frame).position.compile(
        parameters=parameters, sparse=False) for frame in frames]
    x, keys = np.array(world.state.positions), world.state.keys()
    dofs = [world.get_connection_by_name(j).dof for j in START if j.startswith("r_")]
    dofs.append(world.get_connection_by_name("torso_lift_joint").dof)
    columns = []
    for d in dofs:
        low, high = d.limits.lower.position, d.limits.upper.position
        low, high = (-np.pi, np.pi) if low is None else (low, high)
        # an arm close to its limits gets to a place, but not on from there
        pad = 0.05 * (high - low)
        columns.append((keys.index(d.id), low + pad, high - pad))
    rng = np.random.default_rng(seed)
    points = np.empty((count, len(frames), 3), np.float32)
    for n in range(count):
        for index, low, high in columns:
            x[index] = rng.uniform(low, high)
        for m, f in enumerate(functions):
            points[n, m] = np.asarray(f(x)).ravel()[:3]
    return points


def grid_of(positions, minimum_samples, margin_cells):
    shape = np.ceil((UPPER - LOWER) / SPACING).astype(int) + 1
    index = np.round((positions - LOWER) / SPACING).astype(int)
    index = index[((index >= 0) & (index < shape)).all(1)]
    counts = np.zeros(shape, int)
    np.add.at(counts, tuple(index.T), 1)
    cells = binary_closing(counts >= minimum_samples)
    return binary_erosion(cells, iterations=margin_cells) if margin_cells else cells


@dataclass(kw_only=True)
class ArmReach:
    """
    The cells around the base the hand gets to, as a grid in the frame of the base.

    If the hand is held, it points along x of the root, so there is one grid for each
    heading of the base.
    """

    points: np.ndarray
    """The shoulder, elbow, wrist and hand of every sample."""
    hold: bool
    grids: list[np.ndarray] = field(repr=False)
    """Cells with a margin, to choose a pose by."""
    loose_grids: list[np.ndarray] = field(repr=False)
    """The same without the margin, to accept a pose the base ended up in."""
    tree: cKDTree = field(repr=False)
    """Over the hands of the samples, or over their wrists if the hand is held."""
    forearms: np.ndarray = field(repr=False)

    @classmethod
    def of(cls, world, tip, hold=False, minimum_samples=3):
        if not SAMPLES.exists():
            np.savez_compressed(SAMPLES, points=sample_arm(world, tip))
        points = np.load(SAMPLES)["points"]
        forearms = points[:, 2] - points[:, 1]
        forearms /= np.linalg.norm(forearms, axis=1, keepdims=True)
        if hold:
            loose_grids = []
            for yaw in YAWS:
                direction = cls.held_direction(yaw)
                usable = cls.can_point(forearms, direction)
                loose_grids.append(grid_of(points[usable, 2] + TOOL_OFFSET * direction, minimum_samples, 0))
        else:
            loose_grids = [grid_of(points[:, 3], minimum_samples, 0)] * YAW_BINS
        grids = [binary_erosion(grid) for grid in loose_grids]
        return cls(points=points, hold=hold, grids=grids, loose_grids=loose_grids, tree=cKDTree(points[:, 2 if hold else 3]), forearms=forearms)

    @staticmethod
    def held_direction(yaw):
        """:return: Where a hand along x of the root points, seen from a base with this heading."""
        return np.array([np.cos(yaw), -np.sin(yaw), 0.0])

    @staticmethod
    def can_point(forearms, direction):
        angles = np.arccos(np.clip(forearms @ direction, -1, 1))
        return (FLEX[0] < angles) & (angles < FLEX[1])

    def cells(self, yaw, loose=False):
        return (self.loose_grids if loose else self.grids)[int(np.round((yaw + np.pi) / (2 * np.pi / YAW_BINS))) % YAW_BINS]

    def arm_fits(self, boxes, base_pose, goal, radius=0.06, minimum=3):
        """Whether some arms with the hand at the goal keep clear of the boxes with all their links."""
        x, y, yaw = base_pose
        c, s = np.cos(yaw), np.sin(yaw)
        root_R_base = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        local = (np.asarray(goal) - [x, y, 0]) @ root_R_base
        direction = self.held_direction(yaw)
        center = local - TOOL_OFFSET * direction if self.hold else local
        near = np.array(self.tree.query_ball_point(center, radius), int)
        if self.hold and len(near):
            near = near[self.can_point(self.forearms[near], direction)]
        if len(near) < minimum:
            return False
        shoulder, elbow, wrist = (self.points[near, m] for m in range(3))
        t = np.array([0.35, 0.7, 1.0])[None, :, None]
        along = np.concatenate([shoulder[:, None] * (1 - t) + elbow[:, None] * t,
                                elbow[:, None] * (1 - t) + wrist[:, None] * t], 1)
        along = along @ root_R_base.T + [x, y, 0]
        distance = np.min([box.signed_distance(along) for box in boxes], axis=0)
        return int((distance.min(1) > ARM_RADIUS).sum()) >= minimum
