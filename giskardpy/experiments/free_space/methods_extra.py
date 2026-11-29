"""More ways of guiding the hand, among them ones that react to changes of the world."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from run import (CartesianPositionTrajectory, FreeSpaceCartesianPosition, HARD, SOFT, boxes_of_world,
                 densify, gcs_path, point, tip_of)
from fast_field import FastGeodesicField
from shortcut import shortcut

REFRESH_TICKS = 10


def current_boxes(world):
    return boxes_of_world(world, set(world.robot_bodies_with_collision))


def fast_field(*, boxes, lower, upper, goal, spacing=0.05, **_):
    return FastGeodesicField(boxes=boxes, lower=lower, upper=upper, goal=goal, spacing=spacing,
                             hard_clearance=HARD, soft_clearance=SOFT)


def short_gcs_path(world, start, goal):
    path, _ = gcs_path(world, start, goal)
    return None if path is None else shortcut(path, current_boxes(world), HARD)


@dataclass(eq=False, repr=False, kw_only=True)
class ReplanningTrajectory(CartesianPositionTrajectory):
    """Follows a path that is planned again from where the hand is."""
    plan: Any
    ticks: int = field(default=0, init=False)
    failures: int = field(default=0, init=False)

    def on_tick(self):
        self.ticks += 1
        if self.ticks % REFRESH_TICKS == 0:
            try:
                path = self.plan(tip_of(self.context.world))
            except Exception:
                path = None
            if path is None or len(path) < 2:
                # keeps following the last path
                self.failures += 1
            else:
                self._goal_points_np = densify(path)
                self.current_index = 0
        return super().on_tick()


@dataclass(eq=False, repr=False, kw_only=True)
class RefreshingField(FreeSpaceCartesianPosition):
    """Follows a field that is computed again for the current world."""
    make_field: Any
    ticks: int = field(default=0, init=False)
    failures: int = field(default=0, init=False)

    def on_tick(self):
        self.ticks += 1
        if self.ticks % REFRESH_TICKS == 0:
            try:
                self.geodesic_field = self.make_field()
            except (ValueError, RuntimeError):
                self.failures += 1
        return super().on_tick()


def trajectory(world, chain, path, plan=None):
    if path is None:
        return None
    arguments = dict(kinematic_chain=chain, look_ahead_distance=0.05,
                     goal_points=[point(world, p) for p in densify(path)])
    task = CartesianPositionTrajectory(**arguments) if plan is None else ReplanningTrajectory(plan=plan, **arguments)
    return [task], path, None


def field_task(world, chain, goal, task):
    def target(x):
        direction, cost = task.geodesic_field.lookup(x)
        return x + direction * cost
    return [task], None, target


def gcs_short(*, world, chain, start, goal, **_):
    return trajectory(world, chain, short_gcs_path(world, start, goal))


def gcs_short_replan(*, world, chain, start, goal, **_):
    return trajectory(world, chain, short_gcs_path(world, start, goal), lambda x: short_gcs_path(world, x, goal))


def field5(*, world, chain, goal, **scene):
    scene["spacing"] = 0.05
    return field_task(world, chain, goal, FreeSpaceCartesianPosition(
        kinematic_chain=chain, goal_point=point(world, goal), geodesic_field=fast_field(goal=goal, **scene)))


def field5_refresh(*, world, chain, goal, lower, upper, boxes, **_):
    make = lambda: fast_field(boxes=current_boxes(world), lower=lower, upper=upper, goal=goal)
    return field_task(world, chain, goal, RefreshingField(
        kinematic_chain=chain, goal_point=point(world, goal), geodesic_field=make(), make_field=make))


def field5_path_replan(*, world, chain, start, goal, lower, upper, boxes, **_):
    plan = lambda x: fast_field(boxes=current_boxes(world), lower=lower, upper=upper, goal=goal).trace(x)
    return trajectory(world, chain, plan(start), plan)


from whole_body import whole_body, whole_body_locked, whole_body_gcs, whole_body_refresh, whole_body_trace

from stand import stand_and_reach, stand_gcs, stand_trace

EXTRA = dict(stand=stand_and_reach, stand_trace=stand_trace, stand_gcs=stand_gcs, whole_body=whole_body, whole_body_locked=whole_body_locked, whole_body_trace=whole_body_trace, whole_body_refresh=whole_body_refresh, whole_body_gcs=whole_body_gcs, gcs_short=gcs_short, gcs_short_replan=gcs_short_replan, field5=field5,
             field5_refresh=field5_refresh, field5_path_replan=field5_path_replan)
