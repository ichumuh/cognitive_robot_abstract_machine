"""
Randomised scenes for the mobile PR2, and the methods compared in them.

Usage: bench.py <family> <first scene> <number of scenes> <output.jsonl> <method>... [hold] [rviz]
Families: wall, clutter, window, island
"""
from __future__ import annotations
import json, random, sys, time, uuid
_rng = random.Random(0)
uuid.uuid4 = lambda: uuid.UUID(int=_rng.getrandbits(128), version=4)
import logging
import numpy as np
import run
from run import *
from geodesic_field import ObstacleBox
from methods import METHODS
from bullet_sphere_detector import mesh_contacts
from giskardpy.motion_statechart.tasks.joint_tasks import JointDamping
import avoidance as avoidance_options
from wiggle import arm_columns, wiggle_of
logging.disable(logging.INFO)

BOUNDS = {"island": (np.array([-1.2, -2.0, 0.2]), np.array([3.2, 2.0, 1.7]))}
DEFAULT_BOUNDS = (np.array([-0.4, -1.5, 0.2]), np.array([1.9, 1.3, 1.7]))
SPACING = 0.03


def boxes_of_family(family, rng):
    """:return: The boxes and the region goals are drawn from."""
    u = rng.uniform
    if family == "wall":
        bottom, top = u(0.0, 0.5), u(0.85, 1.35)
        depth, x = u(0.3, 0.7), u(0.75, 0.95)
        return ([("panel", (x, u(-0.2, -0.05), (bottom + top) / 2), (depth, 0.03, top - bottom))],
                ((0.5, 0.1, 0.5), (1.0, 0.5, 1.1)))
    if family == "clutter":
        return ([(f"box{i}", (u(0.5, 1.5), u(-1.1, 0.9), u(0.4, 1.5)), tuple(u(0.1, 0.5, 3))) for i in range(7)],
                ((0.6, -1.0, 0.4), (1.5, 0.8, 1.4)))
    if family == "window":
        y, z, w, h, x = u(-0.5, 0.2), u(0.75, 1.15), u(0.40, 0.65), u(0.40, 0.65), u(1.0, 1.1)
        return ([("below", (x, 0, (z - h / 2) / 2), (0.04, 3.4, z - h / 2)),
                 ("above", (x, 0, (z + h / 2 + 1.9) / 2), (0.04, 3.4, 1.9 - z - h / 2)),
                 ("left", (x, (y + w / 2 + 1.7) / 2, z), (0.04, 1.7 - y - w / 2, h)),
                 ("right", (x, (y - w / 2 - 1.7) / 2, z), (0.04, 1.7 + y - w / 2, h))],
                ((x + 0.2, y - 0.3, z - 0.3), (x + 0.4, y + 0.3, z + 0.3)))
    if family == "island":
        width, depth, height = u(1.0, 1.8), u(0.6, 0.9), u(0.6, 0.9)
        front = u(0.9, 1.0)
        return ([("island", (front + depth / 2, u(-0.3, 0.3), height / 2), (depth, width, height))],
                ((front + depth + 0.2, -0.6, 0.4), (front + depth + 0.5, 0.6, 1.0)))
    raise ValueError(family)


def make_scene(base, family, seed):
    """
    :return: A world, its goal and the length of the shortest route of the hand. The
        straight line of the hand is blocked, and some route of the hand is free.
    """
    rng = np.random.default_rng([seed, sum(map(ord, family))])
    robot_bodies = set(base.robot_bodies_with_collision)
    start = tip_of(base)
    lower, upper = BOUNDS.get(family, DEFAULT_BOUNDS)
    for attempt in range(500):
        boxes, (low, high) = boxes_of_family(family, rng)
        goal = rng.uniform(low, high)
        obstacles = [ObstacleBox(root_T_box=np.block([[np.eye(3), np.array(c)[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]),
                                 size=np.array(s, float)) for _, c, s in boxes]
        clear = lambda p: min(o.signed_distance(np.asarray(p)[None])[0] for o in obstacles)
        if clear(start) < HARD + 0.02 or clear(goal) < HARD + 0.04:
            continue
        line = np.linspace(start, goal, 100)
        if min(clear(p) for p in line) > 0.0:
            continue
        shortest = GeodesicField(boxes=obstacles, lower=lower, upper=upper, goal=goal, spacing=SPACING,
                                 hard_clearance=HARD, soft_clearance=HARD + 1e-3).trace(start)
        if shortest is None:
            continue
        world = deepcopy(base)
        add_boxes(world, boxes)
        world.collision_manager.update_collision_matrix()
        contacts = [c for c in world.collision_manager.compute_collisions().contacts
                    if (c.body_a in robot_bodies_of(world)) != (c.body_b in robot_bodies_of(world))]
        if any(c.distance < 0.06 for c in contacts):
            continue
        return world, goal, length_of(shortest), shortest[:, 2].max()
    raise RuntimeError("no scene found")


def robot_bodies_of(world):
    return set(world.robot_bodies_with_collision)


def length_of(path):
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def why_stopped(world):
    """The joints at their limits and the close obstacles of the final state."""
    limits = []
    for connection in world.connections:
        if not str(connection.name).startswith(("pr2/r_", "r_")) or "gripper" in str(connection.name):
            continue
        for dof in connection.active_dofs if hasattr(connection, "active_dofs") else []:
            low, high = dof.limits.lower.position, dof.limits.upper.position
            value = world.state[dof.id].position
            if low is not None and value < low + 0.03 or high is not None and value > high - 0.03:
                limits.append(str(dof.name).split("/")[-1])
    bodies = robot_bodies_of(world)
    close = {}
    for c in world.collision_manager.compute_collisions().contacts:
        if (c.body_a in bodies) != (c.body_b in bodies) and c.distance < 0.06:
            link = c.body_a if c.body_a in bodies else c.body_b
            close[str(link.name).split("/")[-1]] = round(100 * float(c.distance), 1)
    return dict(limits=limits, close=close)


def base_motion(poses, driving, tick_seconds=0.05):
    """
    How the base moved. Slow motion is what makes the casters of the PR2 reorient, and
    a start is every time it sets off from standing still.
    """
    poses = np.array(poses)
    steps = np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1)
    turns = np.abs(np.diff(np.unwrap(poses[:, 2])))
    # a point half a metre from the center, so that turning counts as moving
    speed = (steps + 0.5 * turns) / tick_seconds
    moving = speed > 0.005
    result = dict(base_m=round(float(steps.sum()), 3), base_turn_deg=round(float(np.degrees(turns.sum())), 1),
                  base_slow_s=round(tick_seconds * float((moving & (speed < 0.10)).sum()), 2),
                  base_starts=int(moving[0]) + int((moving[1:] & ~moving[:-1]).sum()) if len(moving) else 0)
    if driving is not None:
        free = ~np.array(driving[:len(steps)], bool)
        result["base_m_not_driving"] = round(float(steps[:len(free)][free].sum()), 3)
    return result


def execute_method(world, method, goal, *, lower, upper, hold=False, title=None, maximum_ticks=1200, before_tick=None, after_tick=None, avoidance=None):
    robot = world.get_semantic_annotations_by_type(AbstractRobot)[0]
    tip = world.get_kinematic_structure_entity_by_name(TIP)
    chain = KinematicChain(root=world.root, tip=tip)
    start = tip_of(world)
    boxes = boxes_of_world(world, robot_bodies_of(world))
    run.LOWER, run.UPPER, run.HOLD = lower, upper, hold
    t = time.perf_counter()
    made = METHODS[method](world=world, chain=chain, robot=robot, start=start, goal=np.asarray(goal, float),
                           boxes=boxes, lower=lower, upper=upper, spacing=SPACING)
    setup = time.perf_counter() - t
    if made is None:
        return dict(outcome="NO PATH")
    nodes, path, target_of = made
    executor = StatechartExecutor(context=StatechartContext(world=world), extensions=[MotionControl()])
    chart = Statechart(context=executor.context)
    if hold:
        nodes = nodes + [CartesianOrientation(kinematic_chain=chain, goal_orientation=RotationMatrix(reference_frame=world.root))]
    avoidance_options.set_contacts(world, robot)
    if avoidance_options.REAL_AVOIDANCE:
        with world.modify_world():
            robot.substitute_spheres_in_external_checks()
        if avoidance_options.REAL_DAMPING:
            nodes = nodes + [JointDamping(weight=avoidance_options.REAL_DAMPING, connections=[world.get_connection_by_name(n) for n in arm_columns(world)[1]
                                                       if not n.startswith("torso")])]
    if avoidance_options.ARM_DAMPING:
        nodes = nodes + [avoidance_options.ArmDamping(damping_weight=avoidance_options.ARM_DAMPING)]
    chart.add_nodes(nodes=nodes + (avoidance_options.avoidance_nodes(robot, boxes) if avoidance is None
                                   else [make(robot=robot) for make in avoidance]))
    executor.compile(statechart=chart)
    view = run.RvizView(world, goal, title, shows_spheres=avoidance is None and avoidance_options.SPHERES) if run.SHOW and title else None
    if view:
        view.show_start(start, path)
    outcome, tips, states, ticks, clearance = "TIMEOUT", [start], [], [], np.inf
    planar = lambda b: (b[0, 3], b[1, 3], np.arctan2(b[1, 0], b[0, 0]))
    base_poses = [planar(base_of(world))]
    bodies = robot_bodies_of(world)
    try:
        for tick in range(maximum_ticks):
            if before_tick:
                before_tick(world, tick)
            t = time.perf_counter()
            executor.tick()
            ticks.append(time.perf_counter() - t)
            tips.append(tip_of(world))
            base_poses.append(planar(base_of(world)))
            states.append(np.array(world.state.positions))
            if after_tick:
                after_tick(world, nodes[0], executor)
            if view:
                task = nodes[0]
                view.show_base(base_poses[-1], getattr(task, "stand", None), task.mode.value if hasattr(task, "mode") else None)
                view.tick(tips[-1], target_of(tips[-1]) if target_of else None)
            # by the meshes, whatever the avoidance uses
            for c in mesh_contacts(world):
                if (c.body_a in bodies) != (c.body_b in bodies):
                    clearance = min(clearance, float(c.distance))
            if np.linalg.norm(tips[-1] - goal) < 0.01:
                outcome = "reached"
                break
            if tick > 150 and np.ptp(np.array(states[-100:]), axis=0).max() < 0.01:
                outcome = "STALLED"
                break
    except CollisionViolatedError:
        outcome = "VIOLATED"
    finally:
        executor.finish_run()
        if view:
            view.close(outcome)
    tips = np.array(tips)
    result = dict(outcome=outcome, seconds=round(len(ticks) * 0.05, 2), length=round(length_of(tips), 3),
                  top=round(float(tips[:, 2].max()), 3), error_cm=round(100 * float(np.linalg.norm(tips[-1] - goal)), 1),
                  clearance_cm=None if np.isinf(clearance) else round(100 * clearance, 1),
                  setup_ms=round(1e3 * setup), tick_ms=round(1e3 * float(np.median(ticks)), 2),
                  refresh_failures=getattr(nodes[0], 'failures', None),
                  tick_ms_max=round(1e3 * float(np.max(ticks[5:] or ticks)), 1),
                  # `stand` chooses its first pose in the first tick, which the other value leaves out
                  first_ticks_ms_max=round(1e3 * float(np.max(ticks[:5])), 1) if ticks else None)
    log = getattr(nodes[0], "log", None)
    if log:
        modes = [bool(m) for m, _ in log]
        result |= dict(driving_s=round(0.05 * sum(modes), 1), switches=sum(a != b for a, b in zip(modes, modes[1:])),
                       driving_at_end=modes[-1], base_cost_start=round(float(log[0][1]), 2), base_cost_end=round(float(log[-1][1]), 2))
    if getattr(nodes[0], "events", None):
        result["events"] = nodes[0].events
        result["checked"] = nodes[0].chooser.checked
    if len(base_poses) > 1:
        result |= base_motion(base_poses, [m for m, _ in log] if log else None)
    if states:
        result |= wiggle_of(np.array(states)[:, arm_columns(world)[0]])
        result["torso_m"] = round(float(np.abs(np.diff(np.array(states)[:, arm_columns(world)[0][-1]])).sum()), 4)
    if outcome != "reached":
        result |= why_stopped(world)
    return result


if __name__ == "__main__":
    family, first, count, output = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    hold = "hold" in sys.argv
    methods = [a for a in sys.argv[5:] if a not in ("hold", "rviz")]
    unknown = set(methods) - set(METHODS)
    if unknown or not methods:
        sys.exit(f"unknown methods {unknown}, expected some of {sorted(METHODS)}")
    lower, upper = BOUNDS.get(family, DEFAULT_BOUNDS)
    base = pr2_world([], mobile=True)
    prepare(base, (0.65, -0.40, 0.75))
    with open(output, "a") as file:
        for seed in range(first, first + count):
            world, goal, shortest, top = make_scene(base, family, seed)
            initial = configuration_of(world)
            for method in methods:
                trial = deepcopy(world)
                restore(trial, initial)
                try:
                    result = execute_method(trial, method, goal, lower=lower, upper=upper, hold=hold,
                                            title=f"{family} {seed} {'hold ' if hold else ''}{method}")
                except Exception as error:
                    result = dict(outcome=f"EXC {type(error).__name__}", message=str(error)[:200])
                result = dict(family=family, seed=seed, hold=hold, method=method, shortest=round(shortest, 3),
                              shortest_top=round(float(top), 3)) | result
                file.write(json.dumps(result) + "\n"); file.flush()
                print(json.dumps(result), flush=True)
