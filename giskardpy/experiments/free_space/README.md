# Free-space guidance (experiment)

Gives Giskard a notion of free space without a joint-space planner, so it can be combined
with other tasks. The QP and collision avoidance are unchanged, apart from the hard locks of
degrees of freedom (`ConnectionLock` in `giskardpy`).

## Methods

- `stand`: **the current approach.** The base is locked while the arm works. It only drives
  when the arm alone cannot get the hand to the goal from where the base is, and then to the
  cheapest pose from which it can. "Can" means: the goal and the hand are connected through
  cells that are both free and within the sampled reach of the arm (`arm_reach.py`). The hand
  then follows a cost-to-go field through exactly these cells.
- `whole_body`: the earlier approach. The base is never locked, so the hand goal drags it along
  even where no driving is needed. Its success rates hide that the QP moves the base wherever
  it likes.
- `whole_body_locked`: the earlier approach with the lock, which shows that its choice of where
  to drive does not suit the arm.
- `field5`: only the hand field. `gcs`, `gcs_short`: a path from the graph of convex sets, as it
  is and shortened.

## Run

```bash
./view.sh bench.py wall 0 1 /dev/null stand              # one scene in RViz
./tune.sh results/base/x.jsonl 0 8 stand                 # a few scenes of all families
```

`bench.py <wall|clutter|window|island> <first seed> <count> <output> <method>... [hold]`;
`hold` keeps the gripper pointing forward.

RViz needs the fixed frame `map` and two `MarkerArray` displays with durability *Transient
Local*: `/semworld/viz_marker` and `/free_space/guidance`. The guidance shows the goal (green),
the trail of the hand (orange) and of the base (light blue), where the hand is guided to
(magenta), and the pose the base was told to drive to (yellow disc and arrow). The text says
what the robot is doing: `arm` and `retract` with a locked base, `drive` with a free one.

The first run samples the reach of the arm, which takes about 11 s, and keeps it in
`arm_reach_samples.npz`. Delete that file to sample again.

## Results

`results/version_1` and `results/version_2` hold the runs of the earlier approach on scenes that
were not used for tuning. They do not record how the base moved. `results/base` does: `base_m`
is how far it drove, `base_m_not_driving` how much of that while it was not told to drive,
`base_slow_s` how long it crept, which makes the casters of the PR2 reorient, and `base_starts`
how often it set off.

`results/held_out` is the test of the locked base on new scenes, at the commit named in
`version.txt`. All methods but `whole_body` lock the base and choose where to stand in the
same way. No run ended in a collision violation.

| method | gripper free, reached of 100 | base travel, median | gripper forward, reached of 60 | base travel, median |
|---|---|---|---|---|
| `whole_body` | 97 | 1.21 m | 43 | 1.83 m |
| `stand` | 87 | 0.45 m | 40 | 1.13 m |
| `stand_trace` | 87 | 0.45 m | 40 | 1.13 m |
| `stand_gcs` | 87 | 0.48 m | 41 | 1.13 m |

With the base locked, the field read live has no advantage over a path. In the scenes both
`stand` and `whole_body` reach, `stand` takes 10.8 s instead of 5.7 s, and 19.7 s instead of
5.4 s with the gripper forward. Most failures of `stand` are windows.
Choosing where to stand can block a control tick for about a second, which simulated time
does not include.
