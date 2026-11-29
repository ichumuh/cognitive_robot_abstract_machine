"""
Success and base motion per method.

Usage: summarize_base.py <results.jsonl>...
Medians are over all runs of a method, so that a failed run counts too.
"""
import collections, json, sys
import numpy as np

rows = [json.loads(line) for path in sys.argv[1:] for line in open(path)]
groups = collections.defaultdict(list)
for row in rows:
    groups[row["method"], bool(row.get("hold"))].append(row)
families = sorted({row["family"] for row in rows})
for (method, hold), runs in groups.items():
    ok = [r for r in runs if r["outcome"] == "reached"]
    value = lambda key, rs=runs: np.array([r[key] for r in rs if r.get(key) is not None], float)
    still = sum(r.get("base_m", 1) < 0.01 and r.get("base_turn_deg", 9) < 1 for r in ok)
    print(f"{method:24}{' hold' if hold else '     '} reached {len(ok):3}/{len(runs):3} "
          + " ".join(f"{f}:{sum(r['family'] == f for r in ok)}/{sum(r['family'] == f for r in runs)}" for f in families)
          + f" violated {sum(r['outcome'] == 'VIOLATED' for r in runs)} exc {sum(r['outcome'].startswith('EXC') for r in runs)}")
    print(f"    base m med {np.median(value('base_m')):.2f} mean {value('base_m').mean():.2f} | not driving m "
          f"{np.median(value('base_m_not_driving')) if len(value('base_m_not_driving')) else float('nan'):.2f} | turn deg {np.median(value('base_turn_deg')):.0f}"
          f" | slow s mean {value('base_slow_s').mean():.2f} | starts mean {value('base_starts').mean():.1f}"
          f" | stood still in {still} of {len(ok)} reached | seconds med {np.median(value('seconds', ok)):.1f}"
          f" | setup ms med {np.median(value('setup_ms')):.0f} max {value('setup_ms').max():.0f}")
