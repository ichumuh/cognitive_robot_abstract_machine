"""
How long the first tick of `stand` takes, which the benchmark leaves out of its slowest
tick. Run nothing else meanwhile. Usage: timing_first_tick.py <first> <count> [hold]
"""
from __future__ import annotations
import sys
first, count, hold = int(sys.argv[1]), int(sys.argv[2]), "hold" in sys.argv
sys.argv = ["timing_first_tick.py", "wall", "0"]
import bench
from bench import *
from stand import StandAndReach

TIMES = []
original = StandAndReach.on_tick


def on_tick(self):
    t = time.perf_counter()
    result = original(self)
    TIMES.append((1e3 * (time.perf_counter() - t), self.chooser.rooms_computed))
    return result


StandAndReach.on_tick = on_tick
base = pr2_world([], mobile=True)
prepare(base, (0.65, -0.40, 0.75))
rows, warm = [], False
for family in ("wall", "window", "clutter", "island"):
    for seed in range(first, first + count):
        world, goal, *_ = make_scene(base, family, seed)
        for _ in range(1 if warm else 2):
            TIMES.clear()
            lower, upper = BOUNDS.get(family, DEFAULT_BOUNDS)
            execute_method(deepcopy(world), "stand", goal, lower=lower, upper=upper, hold=hold, maximum_ticks=1)
        warm = True
        rows.append((family, seed, *TIMES[0]))
t = np.array([r[2] for r in rows])
print(f"{len(rows)} scenes: median {np.median(t):.0f} ms, p90 {np.percentile(t, 90):.0f}, max {t.max():.0f}; over 50 ms {(t > 50).sum()}, over 200 ms {(t > 200).sum()}, over 1 s {(t > 1000).sum()}")
for family in ("wall", "window", "clutter", "island"):
    f = np.array([r[2] for r in rows if r[0] == family]); n = [r[3] for r in rows if r[0] == family]
    print(f"   {family:8} median {np.median(f):5.0f} ms, max {f.max():5.0f} ms, rooms computed: median {np.median(n):.0f}, max {max(n)}")
