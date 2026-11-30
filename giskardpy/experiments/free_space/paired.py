"""
Compares the first file with each other one, scene by scene, whatever their methods are.

Usage: paired.py <results.jsonl> <results.jsonl>...
The p-values are two-sided sign tests, not corrected for comparing several versions.
"""
import json, sys
from math import comb
from pathlib import Path
import numpy as np


def read(path):
    return {(r["family"], r["seed"], bool(r["hold"])): r for r in map(json.loads, open(path))}


first = read(sys.argv[1])
for path in sys.argv[2:]:
    other = read(path)
    assert first.keys() == other.keys(), "not the same scenes"
    ok = lambda r: r["outcome"] == "reached"
    wins = sum(ok(first[k]) and not ok(other[k]) for k in first)
    losses = sum(ok(other[k]) and not ok(first[k]) for k in first)
    n = wins + losses
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n)
    both = [k for k in first if ok(first[k]) and ok(other[k])]
    median = lambda rows, key: np.median([rows[k][key] for k in both])
    print(f"{Path(sys.argv[1]).stem} against {Path(path).stem}: only the first {wins}, only the other {losses}, p = {p:.3g}; in the {len(both)} both reach: "
          + ", ".join(f"{key} {median(first, key):.2f} vs {median(other, key):.2f}" for key in ("seconds", "base_m", "wiggle_rad_per_s", "reversals_per_s")))
