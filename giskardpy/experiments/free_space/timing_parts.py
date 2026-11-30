"""
Where each addition costs time in the control loop.

Usage: timing_parts.py <output.json>

Replays the same recorded states of the robot with each version of the controller, so
that only the version differs, and times its parts. Run nothing else meanwhile.
"""
from __future__ import annotations
import sys
output = sys.argv[1]
sys.argv = ["timing_parts.py", "wall", "0"]
import functools
import bench, avoidance, stand
from bench import *
from stand import *
from arm_room import arm_points
from methods_extra import short_gcs_path
from sphere_avoidance import SPHERES, AvoidanceWithoutArm, SphereAvoidance
from giskardpy.motion_statechart.tasks.joint_tasks import ConnectionLock
from giskardpy.qp.qp_controller import QPController
from giskardpy.motion_statechart.tasks.collision_avoidance import UpdateTemporaryCollisionRules
from semantic_digital_twin.collision_checking.collision_manager import CollisionManager
from semantic_digital_twin.collision_checking.collision_rules import AllowCollisionBetweenGroups

SCENES = [("wall", 0), ("window", 3), ("window", 5), ("clutter", 2), ("clutter", 4), ("island", 0)]
SPENT, SIZES = {}, []


def timed(owner, name, label):
    original = getattr(owner, name)

    @functools.wraps(original)
    def wrapper(self, *args, **kwargs):
        t = time.perf_counter()
        try:
            return original(self, *args, **kwargs)
        finally:
            SPENT[label] = SPENT.get(label, 0.0) + 1e3 * (time.perf_counter() - t)
    setattr(owner, name, wrapper)


def count_size(original):
    @functools.wraps(original)
    def wrapper(self, *, qp_data):
        SIZES.append((len(qp_data.quadratic_weights), qp_data.equality_matrix.shape[0], qp_data.inequality_matrix.shape[0]))
        return original(self, qp_data=qp_data)
    return wrapper


QPController._solve = count_size(QPController._solve)
timed(CollisionManager, "compute_collisions", "collisions")
timed(QPController, "_solve", "solve")
timed(QPController, "compute_command", "qp")
timed(SphereAvoidance, "_update", "spheres")
timed(Statechart, "tick", "statechart")


def record(world, goal, family):
    """:return: The states, derivatives included, of the arm reaching, and the times of slow ticks."""
    lower, upper = BOUNDS.get(family, DEFAULT_BOUNDS)
    states = []

    def after_tick(world, task, executor):
        if task.mode is Mode.ARM:
            states.append(np.array(world.state._data))
    result = execute_method(world, "stand", goal, lower=lower, upper=upper, after_tick=after_tick)
    return states, result["outcome"]


def version(world, robot, boxes, chain, goal, name):
    drive = world.get_body_by_name("base_footprint").parent_connection
    bullet = [ExternalCollisionAvoidance(robot=robot), SelfCollisionAvoidance(robot=robot)]
    spheres = [AvoidanceWithoutArm(robot=robot), SphereAvoidance(boxes=boxes), SelfCollisionAvoidance(robot=robot)]
    lock, damping = ConnectionLock(connections=[drive]), avoidance.ArmDamping(damping_weight=0.1)
    if name == "bullet, 4 contacts":
        avoidance.set_contacts(world, robot, 4)
    extra = {"no avoidance": [], "bullet (today)": bullet, "+ lock": bullet + [lock], "+ damping": bullet + [damping],
             "bullet, 4 contacts": bullet, "spheres": spheres, "spheres + damping": spheres + [damping],
             "spheres + damping + lock": spheres + [damping, lock]}
    if name == "the same, arm not in bullet":
        arm = [world.get_body_by_name(n) for n in json.loads(SPHERES.read_text())]
        arm += [world.get_body_by_name(n) for n in ("r_upper_arm_roll_link", "r_wrist_roll_link")]
        others = [b for b in world.bodies_with_collision if b not in robot_bodies_of(world)]
        rule = AllowCollisionBetweenGroups(body_group_a=arm, body_group_b=others)
        nodes = spheres + [damping, lock, UpdateTemporaryCollisionRules(temporary_rules=[rule])]
    else:
        nodes = extra[name]
    return [CartesianPosition(kinematic_chain=chain, goal_point=point(world, goal))] + nodes


VERSIONS = ["no avoidance", "bullet (today)", "+ lock", "+ damping", "bullet, 4 contacts", "spheres", "spheres + damping",
            "spheres + damping + lock", "the same, arm not in bullet"]


def replay(world, goal, states, name):
    trial = deepcopy(world)
    robot = trial.get_semantic_annotations_by_type(AbstractRobot)[0]
    chain = KinematicChain(root=trial.root, tip=trial.get_kinematic_structure_entity_by_name(TIP))
    boxes = boxes_of_world(trial, robot_bodies_of(trial))
    executor = StatechartExecutor(context=StatechartContext(world=trial), extensions=[MotionControl()])
    chart = Statechart(context=executor.context)
    chart.add_nodes(nodes=version(trial, robot, boxes, chain, goal, name))
    t = time.perf_counter()
    executor.compile(statechart=chart)
    compile_s = time.perf_counter() - t
    rows, errors = [], 0
    for index, state in enumerate([states[0]] * 5 + states):
        trial.state._data[:] = state
        trial.notify_state_change()
        SPENT.clear(); SIZES.clear()
        t = time.perf_counter()
        try:
            executor.tick()
        except Exception as error:
            errors += 1
            if errors == 1:
                print("   ", name, type(error).__name__, str(error)[:120], flush=True)
            if type(error).__name__ == "CollisionViolatedError":
                break
            continue
        total = 1e3 * (time.perf_counter() - t)
        if index >= 5:
            rows.append(dict(SPENT, total=total, variables=SIZES[-1][0], equalities=SIZES[-1][1], inequalities=SIZES[-1][2]))
    return rows, compile_s, errors


def milliseconds(function, repeats=20):
    function()
    times = []
    for _ in range(repeats):
        t = time.perf_counter(); function(); times.append(1e3 * (time.perf_counter() - t))
    return [round(float(np.median(times)), 4), round(float(np.max(times)), 4)]


def one_offs(world, goal, family, states):
    """Times what happens outside of the normal ticks, from where the robot starts."""
    lower, upper = BOUNDS.get(family, DEFAULT_BOUNDS)
    chain = KinematicChain(root=world.root, tip=world.get_kinematic_structure_entity_by_name(TIP))
    boxes = boxes_of_world(world, robot_bodies_of(world))
    (task,), *_ = stand_and_reach(world=world, chain=chain, goal=goal, boxes=boxes, lower=lower, upper=upper)
    ch, hand, tip = task.chooser, task.chooser.hand, tip_of(world)
    b = base_of(world); pose = np.array([b[0, 3], b[1, 3], np.arctan2(b[1, 0], b[0, 0])])
    common = dict(boxes=boxes, lower=lower, upper=upper, spacing=stand.SPACING, hard_clearance=HARD, soft_clearance=SOFT)
    path = PathGuide(hand.trace, goal); path.lookup(tip)
    result = dict(
        field_lookup=milliseconds(lambda: hand.lookup(tip), 300),
        path_lookup=milliseconds(lambda: path.lookup(tip), 300),
        field_build=milliseconds(lambda: FastGeodesicField(goal=goal, **common)),
        trace_path=milliseconds(lambda: hand.trace(tip), 5),
        gcs_path=milliseconds(lambda: short_gcs_path(world, tip, goal), 3),
        base_map_cost=milliseconds(lambda: ch.base_map.cost_to(pose)),
        hand_route_check=milliseconds(lambda: ch._hand_gets_there(*pose, tip, False)),
        arm_room=milliseconds(lambda: ch.room.room(boxes, pose, goal)),
        old_choice=None, room_choice=None)
    room, ch.room = ch.room, None
    result["old_choice"] = milliseconds(lambda: ch.choose(pose), 3)
    ch.room, ch.rooms_computed = room, 0
    result["room_choice"] = milliseconds(lambda: ch.choose(pose), 3)
    result["room_choice_rooms"] = ch.rooms_computed / 4
    try:
        result["reachable_field_build"] = milliseconds(lambda: task.make_field(goal, pose))
    except ValueError:
        pass
    return result


if __name__ == "__main__":
    base = pr2_world([], mobile=True)
    prepare(base, (0.65, -0.40, 0.75))
    everything = dict(ticks={name: [] for name in VERSIONS}, compile={name: [] for name in VERSIONS}, errors={name: 0 for name in VERSIONS}, one_offs={})
    for family, seed in SCENES:
        world, goal, *_ = make_scene(base, family, seed)
        start = deepcopy(world)
        states, outcome = record(deepcopy(world), goal, family)
        print(family, seed, outcome, len(states), "states", flush=True)
        for round_index in range(2):
            # in turns, so that a slow phase of the machine does not hit one version only
            for name in VERSIONS[round_index * 4:] + VERSIONS[:round_index * 4]:
                rows, compile_s, errors = replay(start, goal, states, name)
                everything["ticks"][name] += rows
                everything["compile"][name].append(compile_s)
                everything["errors"][name] += errors
        everything["one_offs"][f"{family} {seed}"] = one_offs(start, goal, family, states)
    json.dump(everything, open(output, "w"))
    parts = ("total", "collisions", "statechart", "spheres", "qp", "solve")
    print(f"\n{'version':30} ticks | median ms: " + " ".join(f"{p:>10}" for p in parts) + " | total p95   p99 | variables equal inequal (mean) | compile s | errors")
    for name, rows in everything["ticks"].items():
        v = lambda p: np.array([r.get(p, 0.0) for r in rows])
        print(f"{name:30} {len(rows):5} |            " + " ".join(f"{np.median(v(p)):10.3f}" for p in parts)
              + f" | {np.percentile(v('total'), 95):9.2f} {np.percentile(v('total'), 99):5.2f} | {v('variables').mean():9.0f} {v('equalities').mean():5.0f} {v('inequalities').mean():7.1f} | {np.median(everything['compile'][name]):.2f} | {everything['errors'][name]}")
    print("\none-offs, median and max ms")
    for scene, values in everything["one_offs"].items():
        print(" ", scene, values)
