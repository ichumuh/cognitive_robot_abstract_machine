"""Where the base goes in one run. Usage: base_trace.py <family> <seed> <method> [hold]"""
import sys
family, seed, method, hold = sys.argv[1], int(sys.argv[2]), sys.argv[3], "hold" in sys.argv
import bench
from bench import *
lower, upper = BOUNDS.get(family, DEFAULT_BOUNDS)
base = pr2_world([], mobile=True)
prepare(base, (0.65, -0.40, 0.75))
world, goal, shortest, top = make_scene(base, family, seed)
for b in boxes_of_world(world, robot_bodies_of(world)):
    print("box", b.root_T_box[:3, 3].round(2), b.size.round(2))
print("tip", tip_of(world).round(2), "goal", goal.round(2), "shortest", round(shortest, 2), "base", base_of(world)[:2, 3].round(2))
rows = []
made = {}
original = METHODS[method]
def spy(**k):
    made["m"] = original(**k); return made["m"]
METHODS[method] = spy
def record(w, tick):
    b = base_of(w)
    task = made["m"][0][0]
    rows.append((tick, *b[:2, 3], np.arctan2(b[1, 0], b[0, 0]), *tip_of(w), getattr(task, "driving", False)))
result = execute_method(world, method, goal, lower=lower, upper=upper, hold=hold, before_tick=record)
print(json.dumps(result))
for r in rows[::10] + rows[-1:]:
    print("t=%5.2f base=(%5.2f,%5.2f) yaw=%6.1f tip=(%5.2f,%5.2f,%5.2f) driving=%s" % (r[0]*.05, r[1], r[2], np.degrees(r[3]), *r[4:7], r[7]))
