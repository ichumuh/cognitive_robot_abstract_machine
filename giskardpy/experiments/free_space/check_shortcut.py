import sys; sys.argv=["bench.py","wall","0","0","/dev/null","gcs"]
from bench import *
from shortcut import shortcut
run.LOWER, run.UPPER = DEFAULT_BOUNDS
base = pr2_world([], mobile=True); prepare(base,(0.65,-0.40,0.75))
for family in ("wall","clutter"):
  for seed in range(5):
    world, goal, best, top = make_scene(base, family, seed)
    boxes = boxes_of_world(world, robot_bodies_of(world)); p,_ = gcs_path(world, tip_of(world), goal)
    if p is None: print(family, seed, "no gcs path"); continue
    t=time.perf_counter(); s = shortcut(p, boxes, HARD); t=time.perf_counter()-t
    dense = resample(s, .01) if False else densify(s)
    print(family, seed, "shortest", round(best,2), "gcs", round(length_of(p),2), "short", round(length_of(s),2), "ms", round(1e3*t), "min clearance", round(min(b.signed_distance(dense).min() for b in boxes),3), "top", round(top,2), round(p[:,2].max(),2), round(s[:,2].max(),2))
