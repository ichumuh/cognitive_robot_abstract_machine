"""Judges the runs of real_runs.sh by the limits set before them. Usage: judge.py <folder>"""
import json, sys
from collections import Counter
from math import comb
from pathlib import Path
import numpy as np

folder = Path(sys.argv[1])
def read(name, kinds=("free", "hold")):
    rows = [json.loads(line) for kind in kinds for line in open(folder / f"{kind}_{name}.jsonl")]
    result = {(r["family"], r["seed"], r["hold"]): r for r in rows}
    assert len(result) == len(rows), "a scene occurs twice"
    return result
ok = lambda r: r["outcome"] == "reached"
for kinds in (("free",), ("hold",), ("free", "hold")):
    print("\n==", "+".join(kinds))
    runs = {n: read(n, kinds) for n in ("mesh", "real", "prototype")}
    assert len({frozenset(r) for r in runs.values()}) == 1, "not the same scenes"
    for n, r in runs.items():
        v = list(r.values())
        c = [x["clearance_cm"] for x in v if x.get("clearance_cm") is not None]
        print(f"{n:10} {len(v)} runs {dict(Counter(x['outcome'] for x in v))} | wiggle mean {np.mean([x['wiggle_rad_per_s'] for x in v if 'wiggle_rad_per_s' in x]):.3f}"
              f" | closest {min(c):.1f} cm, below 4 cm in {sum(x < 4 for x in c)} | base median {np.median([x['base_m'] for x in v if 'base_m' in x]):.2f} m")
    for n in ("mesh", "prototype"):
        a, b = runs["real"], runs[n]
        wins, losses = sum(ok(a[k]) and not ok(b[k]) for k in a), sum(ok(b[k]) and not ok(a[k]) for k in a)
        m = wins + losses
        p = min(1.0, 2 * sum(comb(m, i) for i in range(min(wins, losses) + 1)) / 2 ** m)
        both = [k for k in a if ok(a[k]) and ok(b[k])]
        med = lambda r, key: np.median([r[k][key] for k in both])
        print(f"real against {n}: only real {wins}, only {n} {losses}, p = {p:.3g}; in the {len(both)} both reach: "
              f"time {med(a,'seconds'):.2f} vs {med(b,'seconds'):.2f} s ({med(a,'seconds')/med(b,'seconds'):.2f}x), "
              f"torso {med(a,'torso_m'):.4f} vs {med(b,'torso_m'):.4f} m, base {med(a,'base_m'):.2f} vs {med(b,'base_m'):.2f} m")
