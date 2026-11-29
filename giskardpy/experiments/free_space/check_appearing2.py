import sys
sys.argv=["dynamic.py","x","0","0","/dev/null","field5"]
from dynamic import *
base = pr2_world([], mobile=True); prepare(base,(0.65,-0.40,0.75))
out=[]
for seed in range(20,35):
    w, goal, position, _ = dynamic_scene(base, "clutter", seed)
    place(w, position); w.collision_manager.update_collision_matrix(); mover = w.get_body_by_name("mover")
    d=[float(c.distance) for c in w.collision_manager.compute_collisions().contacts if mover in (c.body_a,c.body_b) and (c.body_a in robot_bodies_of(w))!=(c.body_b in robot_bodies_of(w))]
    if d and min(d)<0.03: out.append(seed)
rows=[json.loads(l) for l in open("results/dynwb2_clutter.jsonl")]
print("RESULT excluded", out)
for m in dict.fromkeys(r["method"] for r in rows):
    rs=[r for r in rows if r["method"]==m and r["seed"] not in out]
    print("RESULT", m, sum(r["outcome"]=="reached" for r in rs), "/", len(rs), "violated", sum(r["outcome"]=="VIOLATED" for r in rs))
