"""
Which poses of the base the arm really gets to the goal from, to compare ways to judge
a pose by.

Usage: pose_data.py <family> <first> <count> <poses per scene> <output.jsonl> [hold]
Every pose passes the loose check, the rest is the arm's job with a locked base.
"""
from __future__ import annotations
import os
import sys
# the base has to stay where it is put
os.environ["STAND_UNLOCK"] = "never"
arguments = sys.argv[1:]
import bench
from bench import *
import stand
from stand import *
from methods import METHODS
import avoidance as options


def arm_only(**arguments):
    nodes, path, target = stand_and_reach(**arguments)
    nodes[0].maximum_attempts = 0
    return nodes, path, target


METHODS["arm_only"] = arm_only


def place_base(world, x, y, yaw):
    """Puts the base there without moving the joints."""
    drive = world.get_body_by_name("base_footprint").parent_connection
    drive.origin = T.from_xyz_rpy(x=x, y=y, yaw=yaw, reference_frame=world.root)
    world.notify_state_change()
    assert np.allclose(base_of(world)[:2, 3], [x, y], atol=1e-6)


def carrying(base):
    """Moves the hand to where it waits while driving, with the base standing still."""
    x, y = base_of(base)[:2, 3]
    b = base_of(base)
    prepare(base, (b @ np.append(CARRY, 1.0))[:3])


if __name__ == "__main__":
    family, first, count, per_scene, output = arguments[0], *map(int, arguments[1:4]), arguments[4]
    hold = "hold" in arguments
    run.HOLD = hold
    lower, upper = BOUNDS.get(family, DEFAULT_BOUNDS)
    base = pr2_world([], mobile=True)
    prepare(base, (0.65, -0.40, 0.75))
    ready = deepcopy(base)
    carrying(ready)
    with open(output, "a") as file:
        for seed in range(first, first + count):
            rng = np.random.default_rng(seed)
            world, goal, *_ = make_scene(base, family, seed)
            robot_start = configuration_of(ready)
            boxes = boxes_of_world(world, robot_bodies_of(world))
            chain = KinematicChain(root=world.root, tip=world.get_kinematic_structure_entity_by_name(TIP))
            (task,), *_ = stand_and_reach(world=world, chain=chain, goal=goal, boxes=boxes, lower=lower, upper=upper)
            chooser = task.chooser
            base_map = chooser.base_map
            drivable, _ = base_map.cost_to(base_of(world)[:2, 3])
            cells = np.argwhere(np.isfinite(drivable) & (base_map.clearance > BODY_RADIUS + STAND_MARGIN))
            candidates, skipped = [], 0
            for cell in cells[(cells % 2 == 0).all(1)]:
                x, y = base_map.position(cell)
                if np.hypot(x - goal[0], y - goal[1]) > 1.3:
                    continue
                for yaw in YAWS:
                    carry = chooser.carry_position(x, y, yaw)
                    cell = chooser._hand_cell(carry)
                    if chooser.hand.free[tuple(cell)] and np.abs(chooser.hand.lower + chooser.hand.spacing * cell - carry).max() < 0.1 \
                            and chooser.works_from(x, y, yaw, carry, Check.LOOSE):
                        candidates.append((x, y, yaw))
            if not candidates:
                print(family, seed, "no candidates", flush=True)
                continue
            for index in rng.permutation(len(candidates))[:per_scene]:
                pose = candidates[index]
                trial = deepcopy(world)
                trial.state.positions[:] = robot_start["positions"]
                trial.state.velocities[:] = 0; trial.state.accelerations[:] = 0; trial.state.jerks[:] = 0
                trial.notify_state_change()
                place_base(trial, *pose)
                bodies = robot_bodies_of(trial)
                trial.collision_manager.update_collision_matrix()
                if any(c.distance < 0.02 for c in trial.collision_manager.compute_collisions().contacts if (c.body_a in bodies) != (c.body_b in bodies)):
                    skipped += 1
                    continue
                try:
                    result = execute_method(trial, "arm_only", goal, lower=lower, upper=upper, hold=hold, maximum_ticks=400)
                except Exception as error:
                    result = dict(outcome=f"EXC {type(error).__name__} {str(error)[:100]}")
                row = dict(family=family, seed=seed, hold=hold, pose=[float(p) for p in pose], goal=goal.tolist(),
                           strict=bool(chooser.works_from(*pose, chooser.carry_position(*pose))),
                           hand=bool(chooser.works_from(*pose, chooser.carry_position(*pose), Check.HAND)), candidates=len(candidates)) | {
                    k: result.get(k) for k in ("outcome", "seconds", "error_cm", "limits", "close", "wiggle_rad_per_s", "reversals_per_s")}
                file.write(json.dumps(row) + "\n"); file.flush()
            print(family, seed, len(candidates), "candidates", skipped, "skipped", flush=True)
