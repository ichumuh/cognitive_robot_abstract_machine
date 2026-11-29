"""
Runs the same motion with several ways of guiding the tip and compares them.

Usage: run.py <wall|shelf> <seed> [fixed|mobile] [free|hold] [straight|gcs_path|field_path|field] [rviz]
Leaving out free/hold or the guidance runs all of them.
"""
from __future__ import annotations
import itertools, json, random, sys, time, uuid

_rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
uuid.uuid4 = lambda: uuid.UUID(int=_rng.getrandbits(128), version=4)

import numpy as np
from copy import deepcopy
from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from cramph.statechart import Statechart
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.exceptions import CollisionViolatedError
from giskardpy.motion_statechart.tasks.cartesian_tasks import (
    CartesianOrientation, CartesianPosition, CartesianPositionTrajectory)
from giskardpy.motion_statechart.tasks.collision_avoidance import (
    ExternalCollisionAvoidance, SelfCollisionAvoidance)
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix as T, Point3, RotationMatrix
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
from semantic_digital_twin.world_description.graph_of_convex_sets.boxes import VolumetricGraphOfBoundingBoxes
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain
from semantic_digital_twin.world_description.shape_collection import BoundingBoxCollection

from free_space_task import FreeSpaceCartesianPosition
from geodesic_field import GeodesicField, boxes_of_world
from scenes import START, TIP, add_boxes, pr2_world
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.world_description.connections import FixedConnection

HARD, SOFT = 0.16, 0.26
HOLD = False
"""Whether the hand keeps pointing forward."""
LOWER, UPPER = np.array([0.0, -1.1, 0.2]), np.array([1.1, 0.6, 1.6])

SCENES = {
    "wall": dict(
        start=(0.65, -0.40, 0.75), goal=(0.65, 0.12, 0.75),
        boxes=[("panel", (0.80, -0.14, 0.60), (0.60, 0.02, 0.80))]),
    "shelf": dict(
        start=(0.75, -0.38, 0.65), goal=(0.75, -0.38, 1.15),
        boxes=[("bottom", (0.80, -0.38, 0.38), (0.40, 0.90, 0.02)),
               ("middle", (0.80, -0.38, 0.90), (0.40, 0.90, 0.02)),
               ("top", (0.80, -0.38, 1.42), (0.40, 0.90, 0.02)),
               ("left", (0.80, 0.08, 0.90), (0.40, 0.02, 1.06)),
               ("right", (0.80, -0.84, 0.90), (0.40, 0.02, 1.06)),
               ("back", (1.01, -0.38, 0.90), (0.02, 0.94, 1.06))]),
}


GUIDANCES = ("straight", "gcs_path", "field_path", "field")
SHOW = "rviz" in sys.argv
if SHOW:
    from rviz_view import RvizView


def selected(options):
    """The options named on the command line, or all of them if none is."""
    return [o for o in options if o in sys.argv] or list(options)


def check_arguments(arguments, known):
    unknown = [a for a in arguments if a not in known]
    if unknown:
        sys.exit(f"unknown arguments {unknown}, expected some of {sorted(known)}")


LAST_RUN = []


def configuration_of(world):
    """The whole state, base included, and where that puts the hand and the base."""
    return dict(keys=world.state.keys(), positions=np.array(world.state.positions),
                tip=tip_of(world), base=base_of(world))


def restore(world, configuration):
    """Puts the whole robot at rest in `configuration` and checks that it got there."""
    assert world.state.keys() == configuration["keys"]
    world.state.positions[:] = configuration["positions"]
    world.state.velocities[:] = 0
    world.state.accelerations[:] = 0
    world.state.jerks[:] = 0
    world.notify_state_change()
    assert np.allclose(tip_of(world), configuration["tip"], atol=1e-6), "hand not restored"
    assert np.allclose(base_of(world), configuration["base"], atol=1e-6), "base not restored"


def base_of(world):
    return world.get_body_by_name("base_footprint").global_pose.to_np()


def tip_of(world):
    tip = world.get_kinematic_structure_entity_by_name(TIP)
    return world.transform(tip.global_pose, world.root).to_np()[:3, 3]


def point(world, p):
    return Point3(*map(float, p), reference_frame=world.root)


def densify(path, step=0.01):
    out = [path[0]]
    for a, b in zip(path, path[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out += [a + (b - a) * i / n for i in range(1, n + 1)]
    return np.array(out)


def gcs_path(world, start, goal):
    box = VolumetricBoundingBox(*LOWER, *UPPER, origin=T(reference_frame=world.root))
    space = BoundingBoxCollection([box], world.root)
    t = time.perf_counter()
    graph = VolumetricGraphOfBoundingBoxes.free_space_from_world(
        world=world, search_space=space, bloat_obstacles=HARD, obstacle_height_clearance=HARD)
    free_start = point(world, start)
    if not graph.is_free(point=free_start):
        nearest = graph.nearest_free_point(point=free_start).to_np()[:3]
        free_start = point(world, nearest + 1e-4 * (nearest - start) / np.linalg.norm(nearest - start))
    path = graph.path_from_to(free_start, point(world, goal))
    seconds = time.perf_counter() - t
    if path is None:
        return None, seconds
    points = [np.asarray(start)] + [p.to_np()[:3] for p in path]
    # CartesianPositionTrajectory never gets past two equal points
    return np.array([points[0]] + [b for a, b in zip(points, points[1:]) if np.linalg.norm(b - a) > 1e-6]), seconds


def execute(world, guidance, goal, *, avoid=True, hold_orientation=False, push=None,
            push_tick=40, maximum_ticks=1500, title=None):
    robot = world.get_semantic_annotations_by_type(AbstractRobot)[0]
    tip = world.get_kinematic_structure_entity_by_name(TIP)
    chain = KinematicChain(root=world.root, tip=tip)
    result = dict(setup_ms=0.0)
    path = None
    start = tip_of(world)
    boxes = boxes_of_world(world, set(world.robot_bodies_with_collision))
    goal_array = np.array(goal, float)

    def make_field():
        f = GeodesicField(boxes=boxes, lower=LOWER, upper=UPPER, goal=goal_array,
                          hard_clearance=HARD, soft_clearance=SOFT)
        result["setup_ms"] = round(1e3 * (f.sdf_time + f.solve_time))
        return f

    if guidance == "straight":
        task = CartesianPosition(kinematic_chain=chain, goal_point=point(world, goal))
    elif guidance == "field":
        task = FreeSpaceCartesianPosition(
            kinematic_chain=chain, goal_point=point(world, goal), geodesic_field=make_field())
    else:
        if guidance == "gcs_path":
            path, seconds = gcs_path(world, start, goal_array)
            result["setup_ms"] = round(1e3 * seconds)
        else:
            path = make_field().trace(start)
        if path is None:
            return result | dict(outcome="NO PATH")
        result["path_length"] = round(float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()), 3)
        task = CartesianPositionTrajectory(
            kinematic_chain=chain, goal_points=[point(world, p) for p in densify(path)],
            look_ahead_distance=0.05)

    executor = StatechartExecutor(context=StatechartContext(world=world), extensions=[MotionControl()])
    chart = Statechart(context=executor.context)
    nodes = [task]
    if hold_orientation:
        nodes.append(CartesianOrientation(
            kinematic_chain=chain, goal_orientation=RotationMatrix(reference_frame=world.root)))
    if avoid:
        nodes += [ExternalCollisionAvoidance(robot=robot), SelfCollisionAvoidance(robot=robot)]
    chart.add_nodes(nodes=nodes)
    executor.compile(statechart=chart)

    # without a title, such as while preparing, nothing is shown
    view = RvizView(world, goal_array, title) if SHOW and title is not None else None
    if view is not None:
        view.show_start(start, path)
    configurations = []
    base_start, base_travel, pushed_at = base_of(world), 0.0, None
    fixed_base = isinstance(world.get_body_by_name('base_footprint').parent_connection, FixedConnection)
    outcome, tips, ticks, clearance, tilt = "TIMEOUT", [start], [], np.inf, 0.0
    robot_bodies = set(world.robot_bodies_with_collision)
    try:
        for tick in range(maximum_ticks):
            if push is not None and tick == push_tick:
                restore(world, push)
                pushed_at = tick
                tips.append(tip_of(world))
                if view is not None:
                    view.push(tips[-1])
            t = time.perf_counter()
            executor.tick()
            ticks.append(time.perf_counter() - t)
            tips.append(tip_of(world))
            if view is not None:
                target = None
                if guidance == "field":
                    direction, cost = task.geodesic_field.lookup(tips[-1])
                    target = tips[-1] + direction * cost
                view.tick(tips[-1], target)
            configurations.append(configuration_of(world))
            base_travel = max(base_travel, float(np.linalg.norm(configurations[-1]['base'][:2, 3] - base_start[:2, 3])))
            if fixed_base:
                assert np.allclose(configurations[-1]['base'], base_start, atol=1e-9), 'fixed base moved'
            if hold_orientation:
                R = world.transform(tip.global_pose, world.root).to_np()[:3, :3]
                tilt = max(tilt, np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))) if tick > 60 else tilt
            if avoid:
                for c in world.collision_manager.compute_collisions().contacts:
                    if (c.body_a in robot_bodies) != (c.body_b in robot_bodies):
                        clearance = min(clearance, c.distance)
            if np.linalg.norm(tips[-1] - goal_array) < 0.01:
                outcome = "reached"
                break
            if tick > 150 and (push is None or tick > push_tick + 150):
                if np.ptp(np.array(tips[-100:]), axis=0).max() < 0.005:
                    outcome = "STALLED"
                    break
    except CollisionViolatedError as error:
        outcome = "VIOLATED"
    finally:
        executor.finish_run()
        if view is not None:
            view.close(outcome)
    LAST_RUN.clear(); LAST_RUN.extend(configurations)
    tips = np.array(tips)
    sdf = min(float(np.min(b.signed_distance(tips))) for b in boxes) if boxes else np.inf
    return result | dict(
        outcome=outcome, seconds=round(len(ticks) * 0.05, 1),
        pushed=pushed_at is not None,
        recovery_s=round((len(ticks) - (pushed_at or 0)) * 0.05, 2),
        base_travel_cm=round(100 * base_travel, 1),
        error_cm=round(100 * float(np.linalg.norm(tips[-1] - goal_array)), 1),
        robot_clearance_cm=None if np.isinf(clearance) else round(100 * float(clearance), 1),
        tip_clearance_cm=round(100 * sdf, 1), tilt_deg=round(float(tilt), 1),
        tick_ms=round(1e3 * float(np.median(ticks[5:])), 1) if len(ticks) > 5 else None)


def prepare(world, start):
    """Moves the hand to `start`, pointing forward, before there are obstacles."""
    result = execute(world, "straight", start, hold_orientation=True, avoid=False)
    restore(world, configuration_of(world))
    return result


if __name__ == "__main__":
    name = sys.argv[1]
    check_arguments(sys.argv[3:], {"fixed", "mobile", "free", "hold", "rviz", *GUIDANCES})
    scene = SCENES[name]
    mobile = "mobile" in sys.argv
    base = pr2_world([], mobile=mobile)
    print("MOBILE BASE" if mobile else "FIXED BASE")
    print("PREPARE", json.dumps(prepare(base, scene["start"])), "tip", tip_of(base).round(3))
    for hold in () if SHOW else (False, True):
        empty = deepcopy(base)
        add_boxes(empty, [("far", (5, 5, 0.5), (0.1, 0.1, 0.1))])
        print(f"CONTROL no obstacles hold={hold}", json.dumps(execute(empty, "straight", scene["goal"], hold_orientation=hold)), flush=True)
    for hold, guidance in itertools.product([o == "hold" for o in selected(("free", "hold"))], selected(GUIDANCES)):
        world = deepcopy(base)
        add_boxes(world, scene["boxes"])
        print(f"{name:6} hold={hold!s:5} {guidance:10}", json.dumps(execute(
            world, guidance, scene["goal"], hold_orientation=hold,
            title=f"{name}, {'mobile' if mobile else 'fixed'} base, {'gripper forward' if hold else 'gripper free'}, {guidance}")), flush=True)
