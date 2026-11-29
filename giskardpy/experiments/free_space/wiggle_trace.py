"""
Where the arm wiggles and what jumps at the same time.

Usage: wiggle_trace.py <family> <seed> <method> [hold] [noexternal] [noself]
"""
from __future__ import annotations
import sys
import bench
from bench import *
from wiggle import arm_columns, wiggle_of
import pickle
from pathlib import Path


def trace(family, seed, method, hold, avoidance):
    lower, upper = BOUNDS.get(family, DEFAULT_BOUNDS)
    base = pr2_world([], mobile=True)
    prepare(base, (0.65, -0.40, 0.75))
    world, goal, _, _ = make_scene(base, family, seed)
    rows = []

    def after_tick(world, task, executor):
        robot = robot_bodies_of(world)
        manager = world.collision_manager
        contacts = {}
        for c in manager.compute_collisions().contacts:
            if (c.body_a in robot) == (c.body_b in robot):
                kind = "self"
            else:
                kind = "external"
                if c.body_a not in robot:
                    c = c.reverse()
            key = (kind, str(c.body_a.name).split("/")[-1], str(c.body_b.name).split("/")[-1])
            if kind == "external" or c.distance < 0.08:
                contacts[key] = (float(c.distance), np.array(c.root_V_contact_normal_from_b_to_a[:3], float), np.array(c.root_P_point_on_body_a[:3], float))
        target = getattr(task, "last_target", None)
        tip = tip_of(world)
        d = None if target is None else (target - tip) / max(np.linalg.norm(target - tip), 1e-9)
        rows.append(dict(q=np.array(world.state.positions), tip=tip, direction=d, mode=getattr(task, "mode", None) and task.mode.value, contacts=contacts))

    result = execute_method(world, method, goal, lower=lower, upper=upper, hold=hold, after_tick=after_tick, avoidance=avoidance)
    columns, names = arm_columns(world)
    q = np.array([r["q"] for r in rows])[:, columns]
    return result, rows, q, names


def report(result, rows, q, names):
    print({k: result.get(k) for k in ("outcome", "seconds", "error_cm", "reversals_per_s", "wiggle_rad_per_s", "clearance_cm", "events")})
    v = np.diff(q, axis=0) / 0.05
    for m, n in enumerate(names):
        w = wiggle_of(q[:, [m]])
        print(f"  {n:26} reversals/s {w['reversals_per_s']:5}  wiggle {w['wiggle_rad_per_s']:6}  |v| mean {np.abs(v[:, m]).mean():.3f}")
    jumps = np.zeros((len(rows) - 1, 3), bool)  # field, contact normal, contact appears
    for n, (a, b) in enumerate(zip(rows, rows[1:])):
        if a["direction"] is not None and b["direction"] is not None:
            jumps[n, 0] = a["direction"] @ b["direction"] < np.cos(np.radians(15))
        for key in set(a["contacts"]) | set(b["contacts"]):
            ca, cb = a["contacts"].get(key), b["contacts"].get(key)
            near = min(c[0] for c in (ca, cb) if c is not None) < 0.06
            if not near:
                continue
            if ca is None or cb is None:
                jumps[n, 2] = True
            elif ca[1] @ cb[1] < np.cos(np.radians(15)) or np.linalg.norm(ca[2] - cb[2]) > 0.05:
                jumps[n, 1] = True
    accel = np.abs(np.diff(v, axis=0)).sum(1)
    print("  ticks with a jump of: field direction %d, contact point or normal %d, contact appearing or leaving %d, of %d" % (*jumps.sum(0), len(jumps)))
    for m, label in enumerate(("field", "normal/point", "appear")):
        mask = np.convolve(jumps[:, m], [1, 1, 1], "full")[:len(accel)] > 0
        if mask.any() and (~mask).any():
            print(f"    velocity change within 2 ticks of it {accel[mask].mean():.3f}, else {accel[~mask].mean():.3f}")


if __name__ == "__main__":
    family, seed, method = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    # without these, the avoidance is chosen by the options of avoidance.py
    off = {"noexternal", "noself"} & set(sys.argv)
    avoidance = [n for n, name in ((ExternalCollisionAvoidance, "noexternal"), (SelfCollisionAvoidance, "noself")) if name not in off] if off else None
    data = trace(family, seed, method, "hold" in sys.argv, avoidance)
    print(" ".join(sys.argv[1:]))
    report(*data)
