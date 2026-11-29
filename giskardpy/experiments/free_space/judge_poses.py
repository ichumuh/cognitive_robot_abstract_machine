"""
How well different ways to judge a pose of the base tell whether the arm gets to the goal.

Usage: judge_poses.py <poses.jsonl>
"""
import sys, time, json
file = sys.argv[1]
sys.argv = ["judge_poses.py", "wall", "0"]
import bench
from bench import *
from pose_data import carrying
from arm_room import ArmRoom, arm_points

base = pr2_world([], mobile=True)
prepare(base, (0.65, -0.40, 0.75))
ready = deepcopy(base)
carrying(ready)
tip = ready.get_kinematic_structure_entity_by_name(TIP)
rooms = {}
rows = [json.loads(l) for l in open(file)]
scenes, times = {}, []
for r in rows:
    key = r["family"], r["seed"]
    if key not in scenes:
        world, *_ = make_scene(base, *key)
        scenes[key] = boxes_of_world(world, robot_bodies_of(world))
    hold = r["hold"]
    if hold not in rooms:
        rooms[hold] = ArmRoom.of(ready, tip, hold=hold, carry=arm_points(ready, tip))
    t = time.perf_counter()
    r["room"] = rooms[hold].room(scenes[key], r["pose"], r["goal"])
    times.append(time.perf_counter() - t)
    r["wall"] = min(float(b.signed_distance(np.array([[r["pose"][0], r["pose"][1], z]]))[0]) for b in scenes[key] for z in (0.3, 0.8, 1.2))
    r["ok"] = r["outcome"] == "reached"


def auc(score, ok):
    a, b = score[ok], score[~ok]
    return float((a[:, None] > b[None]).mean() + 0.5 * (a[:, None] == b[None]).mean()) if len(a) and len(b) else float("nan")


print(f"room takes {1e3 * np.median(times[1:]):.0f} ms, at most {1e3 * np.max(times[1:]):.0f} ms")
for family in sorted({r["family"] for r in rows}):
    part = [r for r in rows if r["family"] == family]
    ok = np.array([r["ok"] for r in part])
    print(f"\n{family}: {ok.sum()} of {len(ok)} reached; AUC (0.5 is a guess, 1 is perfect)")
    for name in ("strict", "hand", "room", "wall"):
        score = np.array([float(r[name]) for r in part])
        print(f"  {name:7} {auc(score, ok):.2f}", end="")
        if name in ("strict", "hand"):
            for value in (1, 0):
                m = score == value
                print(f"   {'passes' if value else 'fails'}: {ok[m].sum()}/{m.sum()} reached", end="")
        print()
    room = np.array([r["room"] for r in part])
    for low, high in ((-2, 0), (0, 0.02), (0.02, 0.04), (0.04, 0.06), (0.06, 0.08), (0.08, 0.1), (0.1, 1)):
        m = (room >= low) & (room < high)
        print(f"    room {low:5.2f}..{high:4.2f}: {ok[m].sum():3}/{m.sum():3} reached")
    strict = np.array([bool(r["strict"]) for r in part])
    m = strict & (room >= 0.05)
    print(f"    strict and room >= 5 cm: {ok[m].sum()}/{m.sum()};  strict and less: {ok[strict & (room < 0.05)].sum()}/{(strict & (room < 0.05)).sum()}")
