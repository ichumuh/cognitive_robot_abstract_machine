"""
Compares runs of the same scenes, one file per version.

Usage: compare_runs.py <results.jsonl>...
"""
import json, sys
from pathlib import Path
import numpy as np

runs = {Path(p).stem: {(r["family"], r["seed"], r["method"], bool(r["hold"])): r for r in map(json.loads, open(p))} for p in sys.argv[1:]}
first = next(iter(runs))
for name, rows in runs.items():
    v = lambda key, rs: np.array([r[key] for r in rs if r.get(key) is not None], float)
    everything = list(rows.values())
    ok = [r for r in everything if r["outcome"] == "reached"]
    families = sorted({r["family"] for r in everything})
    print(f"{name:20} {len(ok)}/{len(everything)} " + " ".join(f"{f}:{sum(r['family'] == f for r in ok)}" for f in families)
          + f" | bad {sum(r['outcome'].startswith(('EXC', 'VIOL')) for r in everything)} | base m {np.median(v('base_m', everything)):.2f}"
          f" (reaching mean {v('base_m_not_driving', everything).mean():.2f}) turn {np.median(v('base_turn_deg', everything)):.0f}"
          f" slow s {v('base_slow_s', everything).mean():.2f} | s {np.median(v('seconds', ok)):.1f} | wiggle {v('wiggle_rad_per_s', everything).mean():.3f}"
          f" reversals {v('reversals_per_s', everything).mean():.2f} | min clearance {v('clearance_cm', everything).min():.1f}"
          f" | tick ms {np.median(v('tick_ms', everything)):.1f} max {v('tick_ms_max', everything).max():.0f}")
    print("    failed:", [f"{k[0]} {k[1]}" for k, r in rows.items() if r["outcome"] != "reached"])
    if name != first:
        a, b = runs[first], rows
        keys = set(a) & set(b)
        print(f"    against {first}: only this {sum(b[k]['outcome'] == 'reached' != a[k]['outcome'] for k in keys)},"
              f" only {first} {sum(a[k]['outcome'] == 'reached' != b[k]['outcome'] for k in keys)}, of {len(keys)}")
