"""Prints the ticks in which the arm wiggles most. Usage: wiggle_detail.py <family> <seed> <method> [hold] [ticks]"""
import sys
from wiggle_trace import *

family, seed, method = sys.argv[1], int(sys.argv[2]), sys.argv[3]
count = int(sys.argv[-1]) if sys.argv[-1].isdigit() and len(sys.argv) > 4 else 24
result, rows, q, names = trace(family, seed, method, "hold" in sys.argv, None)
report(result, rows, q, names)
v = np.diff(q, axis=0) / 0.05
smooth = np.array([np.convolve(c, np.ones(20) / 20, "same") for c in v.T]).T
extra = np.abs(v - smooth).sum(1)
load = np.convolve(extra, np.ones(count) / count, "valid")
first = int(load.argmax())
print("  wiggle load per second:", np.round([extra[i:i + 20].mean() for i in range(0, len(extra), 20)], 2).tolist())
print("  modes per second:", [rows[i]["mode"] for i in range(0, len(rows), 20)])
print("  tick | velocity of", [n[2:-6] for n in names], "| direction | contacts closer than 8 cm: link, distance, normal")
for t in range(first, min(first + count, len(v))):
    r = rows[t + 1]
    close = sorted((c[0], k[1][2:14], k[2][:8], c[1].round(1).tolist()) for k, c in r["contacts"].items() if k[0] == "external" and c[0] < 0.08)
    print(f"  {t:4} {r['mode']:7}", " ".join(f"{x:6.2f}" for x in v[t]), None if r["direction"] is None else r["direction"].round(2).tolist(),
          "; ".join(f"{k} {100 * d:.1f} {b} {n}" for d, k, b, n in close[:5]))
