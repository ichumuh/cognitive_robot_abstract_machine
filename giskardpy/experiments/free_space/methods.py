"""The ways of guiding the hand. Each returns (nodes, path to show, target to show) or None without a path."""
from __future__ import annotations
import numpy as np
from run import (CartesianPosition, CartesianPositionTrajectory, FreeSpaceCartesianPosition,
                 GeodesicField, HARD, SOFT, densify, gcs_path, point)


def field_of(*, boxes, lower, upper, spacing, goal, hard=HARD, soft=SOFT, **_):
    return GeodesicField(boxes=boxes, lower=lower, upper=upper, goal=goal, spacing=spacing,
                         hard_clearance=hard, soft_clearance=soft)


def trajectory(world, chain, path):
    if path is None:
        return None
    task = CartesianPositionTrajectory(kinematic_chain=chain, look_ahead_distance=0.05,
                                       goal_points=[point(world, p) for p in densify(path)])
    return [task], path, None


def straight(*, world, chain, goal, **_):
    return [CartesianPosition(kinematic_chain=chain, goal_point=point(world, goal))], None, None


def gcs(*, world, chain, start, goal, **_):
    return trajectory(world, chain, gcs_path(world, start, goal)[0])


def field_path(*, world, chain, start, **scene):
    return trajectory(world, chain, field_of(**scene).trace(start))


def field(*, world, chain, goal, **scene):
    cost_to_go = field_of(goal=goal, **scene)
    task = FreeSpaceCartesianPosition(kinematic_chain=chain, goal_point=point(world, goal), geodesic_field=cost_to_go)

    def target(x):
        direction, cost = cost_to_go.lookup(x)
        return x + direction * cost
    return [task], None, target


from methods_extra import EXTRA

METHODS = dict(straight=straight, gcs=gcs, field_path=field_path, field=field, **EXTRA)
