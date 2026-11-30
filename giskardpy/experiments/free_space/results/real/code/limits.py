"""Applies the six limits to versions compared with the meshes. Usage: limits.py <folder> <version>..."""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np

folder = Path(sys.argv[1])
def read(name):
    rows = [json.loads(line) for kind in ("free", "hold") for line in open(folder / f"{kind}_{name}.jsonl")]
    result = {(r["family"], r["seed"], r["hold"]): r for r in rows}
    assert len(result) == len(rows), "a scene occurs twice"
    return result
ok = lambda r: r["outcome"] == "reached"
mesh = read("mesh")
count = lambda runs, start: sum(r["outcome"].startswith(start) for r in runs.values())
wiggle = lambda runs: np.mean([r["wiggle_rad_per_s"] for r in runs.values() if "wiggle_rad_per_s" in r])
closest = lambda runs: min(r["clearance_cm"] for r in runs.values() if r.get("clearance_cm") is not None)
print("mesh", dict(Counter(r["outcome"] for r in mesh.values())), f"wiggle {wiggle(mesh):.3f} closest {closest(mesh)}")
for name in sys.argv[2:]:
    runs = read(name)
    assert runs.keys() == mesh.keys(), "not the same scenes"
    both = [k for k in runs if ok(runs[k]) and ok(mesh[k])]
    ratio = lambda key: np.median([runs[k][key] for k in both]) / np.median([mesh[k][key] for k in both])
    checks = {
        f"reached {sum(map(ok, runs.values()))} vs {sum(map(ok, mesh.values()))}": sum(map(ok, runs.values())) >= sum(map(ok, mesh.values())) - 3,
        f"errors {count(runs, 'EXC')}, stops {count(runs, 'VIOLATED')} vs {count(mesh, 'VIOLATED')}": count(runs, "EXC") == 0 and count(runs, "VIOLATED") <= count(mesh, "VIOLATED"),
        f"wiggle {wiggle(runs):.3f}": wiggle(runs) <= 0.5 * wiggle(mesh),
        f"closest {closest(runs)} cm": closest(runs) >= closest(mesh),
        f"torso x{ratio('torso_m'):.2f}": ratio("torso_m") >= 0.5,
        f"time x{ratio('seconds'):.3f} in {len(both)}": ratio("seconds") <= 1.3,
    }
    split = []
    for hold in (False, True):
        k2 = [k for k in both if k[2] == hold]
        split.append(f"{'forward' if hold else 'free'} {np.median([runs[k]['seconds'] for k in k2]):.2f} vs {np.median([mesh[k]['seconds'] for k in k2]):.2f} s")
    print(f"{name:12} {'PASS' if all(checks.values()) else 'FAIL'} | " + " | ".join(f"{'ok ' if v else 'NO '}{k}" for k, v in checks.items()) + " | " + ", ".join(split)
          + f" | below 4 cm in {sum(r['clearance_cm'] < 4 for r in runs.values() if r.get('clearance_cm') is not None)}")
