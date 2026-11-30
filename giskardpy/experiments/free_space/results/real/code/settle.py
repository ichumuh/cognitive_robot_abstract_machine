"""
Presses the arm against obstacles from the same poses with a locked base and a fixed
target, so that only the avoidance differs. At rest is right, so all motion is wiggling.

Usage: settle.py snapshots <file> | settle.py run <file> <option>...
"""
from __future__ import annotations
import sys, pickle, random
action, file = sys.argv[1], sys.argv[2]
chosen = sys.argv[3:]
sys.argv = ["settle.py", "wall", "0"]
import bench, avoidance
from bench import *
from wiggle import arm_columns, wiggle_of
from wiggle_trace import trace
from bullet_sphere_detector import SphereChecks, mesh_contacts, unchecked_arm_matrix
from giskardpy.motion_statechart.tasks.joint_tasks import ConnectionLock, JointDamping
from semantic_digital_twin.collision_checking.collision_matrix import CollisionMatrix

SCENES = [("window", n) for n in range(8)] + [("window", 503)] + [("clutter", n) for n in range(8)]
OPTIONS = {
    "bullet": {}, "bullet_2": dict(contacts=2), "bullet_4": dict(contacts=4),
    "none": dict(nothing=True),
    "damping_0.1": dict(damping=0.1), "damping_1": dict(damping=1.0),
    "bullet_4_damping_0.1": dict(contacts=4, damping=0.1),
    "spheres": dict(spheres=True), "spheres_light": dict(spheres=True, weight_per_constraint=10.0),
    "spheres_damping_0.1": dict(spheres=True, damping=0.1),
    "spheres_damping_0.03": dict(spheres=True, damping=0.03),
    "spheres_damping_0.3": dict(spheres=True, damping=0.3),
    "spheres_damping_1": dict(spheres=True, damping=1.0),
    "bullet_4_damping_0.3": dict(contacts=4, damping=0.3),
    "bullet_4_damping_1": dict(contacts=4, damping=1.0),
    "bullet_4_damping_3": dict(contacts=4, damping=3.0),
    "bullet_spheres_16": dict(bullet_spheres=16),
    "real_4": dict(real_spheres=4),
    **{f"real_{n}_damping_0.1": dict(real_spheres=n, real_damping=0.1) for n in (1, 4, 8)},
    "real_damping_0.1": dict(real_damping=0.1),
    "real_4_old_arm_damping_0.1": dict(real_spheres=4, damping=0.1, damp_torso=False),
    **{f"real_4_damping_{w}": dict(real_spheres=4, real_damping=w) for w in (0.03, 0.01, 0.003)},
    **{f"real_4_arm_damping_{w}": dict(real_spheres=4, real_damping=w, damp_torso=False) for w in (0.03, 0.01, 0.003)},
    "real_4_arm_damping_0.1": dict(real_spheres=4, real_damping=0.1, damp_torso=False),
    "real_4_old_damping_0.1": dict(real_spheres=4, damping=0.1),
    **{f"bullet_spheres_{n}_damping_0.1": dict(bullet_spheres=n, damping=0.1) for n in (1, 4, 8, 16, 32)},
}


def snapshots():
    result = []
    for family, seed in SCENES:
        outcome, rows, q, names = trace(family, seed, "stand", False, None)
        v = np.diff(q, axis=0) / 0.05
        smooth = np.array([np.convolve(c, np.ones(20) / 20, "same") for c in v.T]).T
        load = np.convolve(np.abs(v - smooth).sum(1), np.ones(20) / 20, "same")
        usable = [t for t in range(len(load)) if rows[t]["mode"] == "arm" and rows[t]["direction"] is not None and any(
            k[0] == "external" and k[1].startswith("r_") and c[0] < 0.06 for k, c in rows[t]["contacts"].items())]
        for t in sorted(usable, key=lambda t: -load[t])[:1]:
            result.append(dict(family=family, seed=seed, tick=t, q=rows[t]["q"], target=rows[t]["tip"] + 0.3 * rows[t]["direction"]))
            print(family, seed, outcome["outcome"], "tick", t, "load", round(float(load[t]), 2), flush=True)
    pickle.dump(result, open(file, "wb"))


def settle(world, target, contacts=0, damping=0.0, nothing=False, spheres=False, bullet_spheres=0, real_spheres=0, real_damping=0.0, damp_torso=True, ticks=300, **arguments):
    robot = world.get_semantic_annotations_by_type(AbstractRobot)[0]
    chain = KinematicChain(root=world.root, tip=world.get_kinematic_structure_entity_by_name(TIP))
    avoidance.set_contacts(world, robot, contacts)
    if bullet_spheres:
        SphereChecks(world, robot, bullet_spheres)
    if real_spheres:
        with world.modify_world():
            robot.substitute_spheres_in_external_checks(max_avoided_collisions=real_spheres)
    nodes = [CartesianPosition(kinematic_chain=chain, goal_point=point(world, target)),
             ConnectionLock(connections=[world.get_body_by_name("base_footprint").parent_connection])]
    if damping:
        nodes.append(avoidance.ArmDamping(damping_weight=damping, damps_torso=damp_torso))
    if real_damping:
        nodes.append(JointDamping(weight=real_damping, connections=[world.get_connection_by_name(n) for n in arm_columns(world)[1] if damp_torso or not n.startswith("torso")]))
    if not nothing:
        nodes += avoidance.avoidance_nodes(robot, boxes_of_world(world, robot_bodies_of(world)), spheres=spheres, **arguments)
    executor = StatechartExecutor(context=StatechartContext(world=world), extensions=[MotionControl()])
    chart = Statechart(context=executor.context)
    chart.add_nodes(nodes=nodes)
    executor.compile(statechart=chart)
    states, clearance, unchecked_clearance, times = [], np.inf, np.inf, []
    bodies = robot_bodies_of(world)
    detector, unchecked = world.collision_manager.collision_detector, unchecked_arm_matrix(world, robot)
    try:
        for tick in range(ticks):
            t = time.perf_counter()
            executor.tick()
            times.append(time.perf_counter() - t)
            states.append(np.array(world.state.positions))
            # by the meshes, whatever the avoidance uses
            clearance = min([clearance] + [float(c.distance) for c in mesh_contacts(world)
                                           if (c.body_a in bodies) != (c.body_b in bodies)])
            unchecked_clearance = min([unchecked_clearance] + [
                float(c.distance) for c in type(detector).check_collisions(detector, unchecked).contacts])
    finally:
        executor.finish_run()
    late = np.array(states)[ticks // 3:][:, arm_columns(world)[0]]
    return dict(wiggle_of(late), moved=float(np.abs(np.diff(late, axis=0)).sum() / (len(late) * 0.05)),
                clearance=100 * clearance, whole_arm=100 * min(clearance, unchecked_clearance), error=100 * float(np.linalg.norm(tip_of(world) - target)), tick_ms=1e3 * float(np.median(times)))


if __name__ == "__main__":
    if action == "snapshots":
        snapshots()
        sys.exit()
    base = pr2_world([], mobile=True)
    prepare(base, (0.65, -0.40, 0.75))
    table = {}
    for shot in pickle.load(open(file, "rb")):
        world, *_ = make_scene(base, shot["family"], shot["seed"])
        for option in chosen or OPTIONS:
            trial = deepcopy(world)
            trial.state.positions[:] = shot["q"]
            trial.state.velocities[:] = 0; trial.state.accelerations[:] = 0; trial.state.jerks[:] = 0
            trial.notify_state_change()
            try:
                row = settle(trial, shot["target"], **OPTIONS[option])
            except Exception as error:
                print(shot["family"], shot["seed"], option, type(error).__name__, str(error)[:150], flush=True)
                continue
            table.setdefault(option, []).append(row)
            print(shot["family"], shot["seed"], f"{option:22}", {k: round(v, 3) for k, v in row.items()}, flush=True)
    print(f"\n{'option':22} runs  median/mean moved rad/s | still moving (>0.05) | reversals/s | min clearance: checked links, with the rest of the arm | error cm | tick ms")
    for option, rows in table.items():
        c = lambda k: np.array([r[k] for r in rows])
        print(f"{option:22} {len(rows):4}  {np.median(c('moved')):.3f} / {c('moved').mean():.3f} | {(c('moved') > 0.05).sum():2} | {c('reversals_per_s').mean():.2f} | "
              f"{c('clearance').min():.1f}, {c('whole_arm').min():.1f} | {np.median(c('error')):.1f} | {np.median(c('tick_ms')):.1f}")
