"""Where the hand gets to while the base stands still, sampled once and kept in a file."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, binary_closing

SAMPLES = Path(__file__).with_name("arm_reach_samples.npz")
SPACING = 0.05
LOWER, UPPER = np.array([-1.1, -1.4, 0.0]), np.array([1.4, 1.2, 2.0])


def sample_arm(world, tip, count=600_000, seed=0):
    """:return: Positions and forward directions of the hand, in the frame of the base."""
    from krrood.symbolic_math.symbolic_math import VariableParameters
    from scenes import START
    base = world.get_body_by_name("base_footprint")
    base_T_tip = world.compose_forward_kinematics_expression(base, tip)
    f = base_T_tip.compile(parameters=VariableParameters.from_lists(world.state.position_float_variables), sparse=False)
    x, keys = np.array(world.state.positions), world.state.keys()
    dofs = [world.get_connection_by_name(j).dof for j in START if j.startswith("r_")]
    dofs.append(world.get_connection_by_name("torso_lift_joint").dof)
    margin = 0.05
    columns = []
    for d in dofs:
        low, high = d.limits.lower.position, d.limits.upper.position
        low, high = (-np.pi, np.pi) if low is None else (low, high)
        # an arm close to its limits gets to a place, but not on from there
        pad = margin * (high - low)
        columns.append((keys.index(d.id), low + pad, high - pad))
    rng = np.random.default_rng(seed)
    positions, rotations = np.empty((count, 3), np.float32), np.empty((count, 3, 3), np.float32)
    for n in range(count):
        for index, low, high in columns:
            x[index] = rng.uniform(low, high)
        T = np.asarray(f(x)).reshape(4, 4)
        positions[n], rotations[n] = T[:3, 3], T[:3, :3]
    return positions, rotations


@dataclass(kw_only=True)
class ArmReach:
    """The cells around the base the hand gets to, as a grid in the frame of the base."""

    cells: np.ndarray

    @classmethod
    def of(cls, world, tip, minimum_samples=3, margin_cells=1):
        if not SAMPLES.exists():
            positions, rotations = sample_arm(world, tip)
            np.savez_compressed(SAMPLES, positions=positions, rotations=rotations)
        positions = np.load(SAMPLES)["positions"]
        shape = np.ceil((UPPER - LOWER) / SPACING).astype(int) + 1
        index = np.round((positions - LOWER) / SPACING).astype(int)
        index = index[((index >= 0) & (index < shape)).all(1)]
        counts = np.zeros(shape, int)
        np.add.at(counts, tuple(index.T), 1)
        cells = binary_closing(counts >= minimum_samples)
        if margin_cells:
            cells = binary_erosion(cells, iterations=margin_cells)
        return cls(cells=cells)
