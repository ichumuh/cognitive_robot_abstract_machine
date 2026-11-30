"""Which skipped link gets close to an obstacle. Usage: closest_unchecked.py <family> <seed>"""
import pickle, sys
family, seed = sys.argv[1], int(sys.argv[2])
sys.argv = ["settle.py", "run", "results/wiggle/shots.pkl"]
import settle as settle_module
from settle import *

shot = next(s for s in pickle.load(open("results/wiggle/shots.pkl", "rb")) if (s["family"], s["seed"]) == (family, seed))
base = pr2_world([], mobile=True)
prepare(base, (0.65, -0.40, 0.75))
world, *_ = make_scene(base, family, seed)
short = lambda body: str(body.name).split("/")[-1]
for option in ("damping_0.1", "bullet_spheres_4_damping_0.1"):
    trial = deepcopy(world)
    trial.state.positions[:] = shot["q"]
    trial.state.velocities[:] = 0; trial.state.accelerations[:] = 0; trial.state.jerks[:] = 0
    trial.notify_state_change()
    closest = {}
    original = settle_module.unchecked_arm_matrix

    def record(world, robot):
        matrix, detector = original(world, robot), world.collision_manager.collision_detector
        check = type(detector).check_collisions

        def checked(self, m):
            result = check(self, m)
            if m is matrix:
                record.tick += 1
                for c in result.contacts:
                    key = f"{short(c.body_a)} - {short(c.body_b)}"
                    if c.distance < closest.get(key, (9, 0))[0]:
                        closest[key] = (float(c.distance), record.tick)
            return result
        type(detector).check_collisions = checked
        record.undo = lambda: setattr(type(detector), "check_collisions", check)
        return matrix
    record.tick = 0
    settle_module.unchecked_arm_matrix = record
    settle_module.settle(trial, shot["target"], **OPTIONS[option])
    record.undo(); settle_module.unchecked_arm_matrix = original
    print(f"{option}:", {k: f"{100 * d:.1f} cm at tick {t}" for k, (d, t) in sorted(closest.items(), key=lambda kv: kv[1])[:3]})
