"""Traces driving in one run of stand. Usage: drive_debug.py <family> <seed> [hold]"""
import sys
import bench
from bench import *
family, seed = sys.argv[1], int(sys.argv[2])
lower, upper = BOUNDS.get(family, DEFAULT_BOUNDS)
base = pr2_world([], mobile=True); prepare(base, (0.65, -0.40, 0.75))
world, goal, *_ = make_scene(base, family, seed)
for b in boxes_of_world(world, robot_bodies_of(world)):
    print("box", b.root_T_box[:3, 3].round(2), b.size.round(2))
print("goal", goal.round(2))
made = {}; original = METHODS["stand"]
def spy(**k):
    made["m"] = original(**k); return made["m"]
METHODS["stand"] = spy
def record(w, tick):
    t = made["m"][0][0]
    if tick % 15 or t.stand is None:
        return
    b = t._base_pose(); c = t.chooser.base_map.cell(b)
    close = {}
    for x in w.collision_manager.compute_collisions().contacts:
        bodies = robot_bodies_of(w)
        if (x.body_a in bodies) != (x.body_b in bodies) and x.distance < 0.08:
            close[str((x.body_a if x.body_a in bodies else x.body_b).name).split("/")[-1]] = round(float(x.distance), 3)
    print(tick, t.mode.value, "base", b.round(2), "stand", t.stand.round(2), "cost", round(float(t.cost_to_stand[c]), 2), "grad", t.drive_gradient[c].round(2),
          "clear", round(float(t.chooser.base_map.clearance[c]), 2), "hand-carry", round(float(np.linalg.norm(tip_of(w) - t.chooser.carry_position(*b))), 2), close)
print(execute_method(world, "stand", goal, lower=lower, upper=upper, hold="hold" in sys.argv, before_tick=record)["outcome"])
