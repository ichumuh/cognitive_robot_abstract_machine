"""Finds scenes in which the obstacle would appear in or at the robot where it starts, whatever the method."""
import sys; out=[]
sys.argv=["dynamic.py","x","0","0","/dev/null","field5"]
from dynamic import *
base = pr2_world([], mobile=True); prepare(base,(0.65,-0.40,0.75))
for family in ("wall","clutter"):
    for seed in range(20):
        w, goal, position, _ = dynamic_scene(base, family, seed)
        place(w, position); w.collision_manager.update_collision_matrix()
        mover = w.get_body_by_name("mover")
        d = [float(c.distance) for c in w.collision_manager.compute_collisions().contacts if mover in (c.body_a, c.body_b) and (c.body_a in robot_bodies_of(w)) != (c.body_b in robot_bodies_of(w))]
        if d and min(d) < 0.03: out.append((family, seed)); print("at robot", family, seed, round(100*min(d),1), "cm", flush=True)
json.dump(out, open("results/appears_at_robot.json","w"))
rows=[json.loads(l) for f in ("dyn_wall","dyn_clutter","dynwb_wall","dynwb_clutter") for l in open(f"results/{f}.jsonl")]
for family in ("wall","clutter"):
    for m in dict.fromkeys(r["method"] for r in rows):
        rs=[r for r in rows if r["method"]==m and r["family"]=="appearing "+family and (family,r["seed"]) not in out]
        print("VALID", family, m, sum(r["outcome"]=="reached" for r in rs), "/", len(rs), "violated", sum(r["outcome"]=="VIOLATED" for r in rs))
for r in rows:
    if (r["family"].split()[1], r["seed"]) in out: print("  excluded", r["family"], r["seed"], r["method"], r["outcome"])
