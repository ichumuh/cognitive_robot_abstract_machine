"""
Compares recovery from pushes.

Usage: push.py <wall|shelf> <seed> <number of random pushes> [fixed|mobile]
       [to_start|random1|random2|...] [gcs_path|gcs_path+replan|field_path|field_path+replan|field] [rviz]
Leaving out the pushes or the guidance runs all of them.
"""
import sys
from run import *
from collections import defaultdict
from scenes import START
from semantic_digital_twin.robots.pr2 import PR2Joint
from semantic_digital_twin.collision_checking.collision_rules import AvoidAllCollisions

name, seed, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
scene, rng = SCENES[name], np.random.default_rng(seed)
ARM = [j for j in START if j.startswith("r_") and "gripper" not in j]
mobile = "mobile" in sys.argv
LABELS = ["to_start"] + [f"random{i + 1}" for i in range(count)]
KEYS = ["gcs_path", "gcs_path+replan", "field_path", "field_path+replan", "field"]
check_arguments(sys.argv[4:], {"fixed", "mobile", "rviz", *LABELS, *KEYS})
base = pr2_world([], mobile=mobile); prepare(base, scene["start"]); home = configuration_of(base)

def fresh(configuration=None):
    world = deepcopy(base)
    add_boxes(world, scene["boxes"])
    if configuration is not None:
        restore(world, configuration)
    return world

print("unpushed", json.dumps(execute(fresh(), "field", scene["goal"])), flush=True)
middle = LAST_RUN[min(40, len(LAST_RUN) - 1)]

probe = fresh()
robot_bodies = set(probe.robot_bodies_with_collision)
all_boxes = boxes_of_world(probe, robot_bodies)
probe.collision_manager.update_collision_matrix()
reasons = defaultdict(int)
def clear(configuration):
    probe.state.positions[:] = configuration["positions"]
    probe.notify_state_change()
    configuration.update(tip=tip_of(probe), base=base_of(probe))
    for c in probe.collision_manager.compute_collisions().contacts:
        names = {str(c.body_a.name).split("/")[-1], str(c.body_b.name).split("/")[-1]}
        if c.distance < (0.06 if "base_link" in names else 0.03):
            reasons["contact"] += 1
            return False
    tip = configuration["tip"]
    if min(b.signed_distance(tip[None])[0] for b in all_boxes) < 0.08 or np.any(tip < LOWER) or np.any(tip > UPPER):
        reasons["hand"] += 1
        return False
    return True
print("middle/home clear:", clear(dict(middle)), clear(dict(home)))

pushes, rejected = [("to_start", home)], 0
while len(pushes) < count + 1:
    c = dict(middle, positions=middle['positions'].copy())
    for j in ARM:
        dof = probe.get_connection_by_name(j).dof
        limits, column = dof.limits, c["keys"].index(dof.id)
        value = c["positions"][column] + rng.uniform(-.5, .5)
        if limits.lower.position is not None: value = max(value, limits.lower.position + .02)
        if limits.upper.position is not None: value = min(value, limits.upper.position - .02)
        c["positions"][column] = value
    if clear(c): pushes.append((f"random{len(pushes)}", c))
    else: rejected += 1
print("rejected pushes", rejected, dict(reasons), "hand moved by push (m):", [round(float(np.linalg.norm(c["tip"] - middle["tip"])), 2) for _, c in pushes])

table = defaultdict(list)
for label, push in pushes:
    if label not in selected(LABELS):
        continue
    for guidance in ("gcs_path", "field_path", "field"):
        runs = {guidance: lambda: execute(fresh(), guidance, scene["goal"], push=push, title=f"{name} {label} {guidance}")}
        if guidance != "field":
            runs[guidance + "+replan"] = lambda: execute(fresh(push), guidance, scene["goal"], title=f"{name} {label} {guidance}+replan")
        for key, run in runs.items():
            if key not in selected(KEYS):
                continue
            try:
                r = run()
            except Exception as e:
                r = dict(outcome=f"EXC {type(e).__name__}", error_cm=None, robot_clearance_cm=None, seconds=None)
            table[key].append(r)
            print(f"{name} {label:9} {key:17} {r['outcome']:9} recovery={r.get('recovery_s')} err={r.get('error_cm')} clear={r.get('robot_clearance_cm')}", flush=True)
print("SUMMARY", name)
for key, rs in table.items():
    ok = [r for r in rs if r["outcome"] == "reached"]
    clears = [r["robot_clearance_cm"] for r in rs if r.get("robot_clearance_cm") is not None]
    others = defaultdict(int)
    for r in rs:
        if r["outcome"] != "reached": others[r["outcome"]] += 1
    print(f"  {key:17} reached {len(ok)}/{len(rs)} median_recovery_s={np.median([r['recovery_s'] for r in ok]) if ok else None} not_pushed={sum(not r.get('pushed') for r in rs) if 'replan' not in key else '-'} min_clear={min(clears) if clears else None} median_setup_ms={np.median([r.get('setup_ms', 0) for r in rs]):.0f} other={dict(others)}")
