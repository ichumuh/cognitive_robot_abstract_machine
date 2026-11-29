"""How much the arm goes back and forth, and what in the controller changes when it does."""
from __future__ import annotations

import numpy as np

TICK_SECONDS = 0.05


def arm_columns(world):
    """:return: The columns of the right arm and the torso in the state, and their names."""
    from scenes import START
    keys = world.state.keys()
    names = [j for j in START if j.startswith("r_")] + ["torso_lift_joint"]
    return [keys.index(world.get_connection_by_name(n).dof.id) for n in names], names


def reversals(velocity, threshold):
    """:return: How often a velocity changes between beyond `threshold` and beyond minus it."""
    sign = np.where(velocity > threshold, 1, np.where(velocity < -threshold, -1, 0))
    sign = sign[sign != 0]
    return int((np.diff(sign) != 0).sum())


def wiggle_of(positions, threshold=0.05, window=20):
    """
    The motion of a joint that a moving average over a second does not have, so going
    somewhere and slowly coming back does not count as wiggling.
    """
    positions = np.asarray(positions)
    if len(positions) < window + 5:
        return dict(reversals_per_s=0.0, wiggle_rad_per_s=0.0)
    velocity = np.diff(positions, axis=0) / TICK_SECONDS
    seconds = len(velocity) * TICK_SECONDS
    kernel = np.ones(window) / window
    smooth = np.array([np.convolve(column, kernel, mode="valid") for column in positions.T]).T
    inside = positions[window // 2: window // 2 + len(smooth)]
    extra = np.abs(np.diff(inside, axis=0)).sum() - np.abs(np.diff(smooth, axis=0)).sum()
    return dict(reversals_per_s=round(sum(reversals(v, threshold) for v in velocity.T) / seconds, 2),
                wiggle_rad_per_s=round(float(extra) / (len(smooth) * TICK_SECONDS), 3))
