"""
Which ticks of whole runs are slow, and why. Run nothing else meanwhile.

Usage: timing_run.py <method> [hold] <family> <seed>...
"""
from __future__ import annotations
import sys
method, hold = sys.argv[1], "hold" in sys.argv
pairs = [a for a in sys.argv[2:] if a != "hold"]
sys.argv = ["timing_run.py", "wall", "0"]
import bench
from bench import *
import stand
from stand import StandAndReach, StandChooser, reach_of, room_of
from free_space_task import FreeSpaceCartesianPosition
from whole_body import WholeBodyField

ROWS, CAUSES = [], {}


def cause(owner, name, label):
    original = getattr(owner, name)

    def wrapper(self, *args, **kwargs):
        t = time.perf_counter()
        try:
            return original(self, *args, **kwargs)
        finally:
            CAUSES[label] = CAUSES.get(label, 0.0) + 1e3 * (time.perf_counter() - t)
    setattr(owner, name, wrapper)


cause(StandChooser, "choose", "choose a pose")
cause(StandChooser, "cost_of_staying", "room of staying")
cause(StandAndReach, "_start_reaching", "new field to reach (and the rest of its start)")
cause(StandAndReach, "_start_retracting", "new field to retract")
for owner in (StandAndReach, WholeBodyField):
    def wrap(original):
        def on_tick(self):
            CAUSES.clear()
            t = time.perf_counter()
            result = original(self)
            ROWS.append((1e3 * (time.perf_counter() - t), dict(CAUSES)))
            return result
        return on_tick
    owner.on_tick = wrap(owner.on_tick)

base = pr2_world([], mobile=True)
prepare(base, (0.65, -0.40, 0.75))
run.HOLD = hold
tip = base.get_kinematic_structure_entity_by_name(TIP)
if method == "stand":
    t = time.perf_counter(); reach_of(base, tip, hold); print(f"once: load the reach of the arm {time.perf_counter() - t:.2f} s")
    t = time.perf_counter(); room_of(base, tip, hold); print(f"once: load the arm poses of the room {time.perf_counter() - t:.2f} s")
everything, slow_sum, slow_count = [], {}, {}
for family, seed in zip(pairs[::2], map(int, pairs[1::2])):
    world, goal, *_ = make_scene(base, family, seed)
    for attempt in range(2):
        # the first run only warms up the compiled functions
        ROWS.clear()
        lower, upper = BOUNDS.get(family, DEFAULT_BOUNDS)
        result = execute_method(deepcopy(world), method, goal, lower=lower, upper=upper, hold=hold)
    times = np.array([r[0] for r in ROWS])
    everything += [t for t in times if t < 5]
    print(f"{family} {seed}: {result['outcome']} after {len(times)} ticks, whole tick median {result['tick_ms']} max {result['tick_ms_max']} ms, setup {result['setup_ms']} ms;"
          f" on_tick over 20 ms: {(times > 20).sum()}, over 50: {(times > 50).sum()}")
    for tick, (t, causes) in enumerate(ROWS):
        if t > 10:
            print(f"    tick {tick:4}: {t:7.0f} ms", {k: round(v) for k, v in causes.items()})
print(f"on_tick without the slow ones: median {np.median(everything):.3f} ms, p99 {np.percentile(everything, 99):.3f} ms")
