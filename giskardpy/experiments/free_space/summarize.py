"""Usage: summarize.py <results.jsonl>..."""
import json, sys
from collections import Counter, defaultdict
import numpy as np
rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
by = {}
for r in rows:
    by[r["family"] + (" hold" if r["hold"] else ""), r["seed"], r["method"]] = r
families = list(dict.fromkeys(k[0] for k in by)); methods = list(dict.fromkeys(k[2] for k in by))
for family in families + ["ALL"]:
    print(f"== {family}")
    keys = sorted({k[:2] for k in by if family in (k[0], "ALL")})
    for m in methods:
        rs = [by[(*k, m)] for k in keys if (*k, m) in by]
        ok = [r for r in rs if r["outcome"] == "reached"]
        if not rs: continue
        q = lambda f: f"{np.median(f):.2f}/{np.percentile(f, 90):.2f}" if len(f) else "-"
        rest = Counter(r["outcome"] for r in rs if r["outcome"] != "reached")
        print(f"  {m:18} {len(ok):3}/{len(rs):<3} | length/shortest med/p90 {q([r['length']/r['shortest'] for r in ok])}"
              f" | extra height m {q([max(0, r['top']-r['shortest_top']) for r in ok])} | s {q([r['seconds'] for r in ok])}"
              f" | min clear {min([r['clearance_cm'] for r in rs if r.get('clearance_cm') is not None], default=None)} | {dict(rest)}")
print("== failures of the live fields")
for (family, seed, m), r in sorted(by.items()):
    if r["outcome"] != "reached" and m.startswith("field"):
        print(f"  {family} {seed} {m}: {r['outcome']} err={r.get('error_cm')} limits={r.get('limits')} close={r.get('close')} {r.get('message','')}")
