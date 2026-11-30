# Free-space guidance (experiment)

Gives Giskard a notion of free space without a joint-space planner, so it can be combined
with other tasks. Giskard itself only gained hard locks of degrees of freedom
(`ConnectionLock`). The other avoidance and the damping below are part of the experiment.

## Methods

- `stand`: **the current approach.** The base is locked while the arm works. It only drives
  when the arm alone cannot get the hand to the goal from where the base is, and then to the
  cheapest pose from which it can. "Can" means: the goal and the hand are connected through
  cells that are both free and within the sampled reach of the arm (`arm_reach.py`). The hand
  then follows a cost-to-go field through exactly these cells. Among these poses, staying
  included, it weighs driving against the room of the whole arm on its best way to the goal
  (`arm_room.py`). The base is unlocked while reaching only once the arm is stuck.
- `whole_body`: the earlier approach. The base is never locked, so the hand goal drags it along
  even where no driving is needed. Its success rates hide that the QP moves the base wherever
  it likes.
- `whole_body_locked`: the earlier approach with the lock, which shows that its choice of where
  to drive does not suit the arm.
- `field5`: only the hand field. `gcs`, `gcs_short`: a path from the graph of convex sets, as it
  is and shortened.

## Avoidance and damping

With Bullet, the arm swings against obstacles without end. `settle.py` shows it with a locked
base and a fixed target. Instead, every sphere of the arm avoids up to three boxes
(`sphere_avoidance.py`), and the joints are lightly damped. The spheres come from the branch
`sphere-approximation`, which `fit_spheres.py` reads without merging it. They reach out of the
links by up to 57 mm and leave up to 16 mm uncovered, and 10 of the 41 are less than 2 cm wide.

This is not a replacement for the collision avoidance of Giskard yet:

- A collision of the right arm with an obstacle does not cancel the motion, so a run with spheres
  cannot end in a violation because of one. The benchmark still measures distances with Bullet
  after every tick, but only of the links that `pr2.srdf` does not leave out. It leaves out
  `r_elbow_flex_link`, `r_forearm_roll_link`, `r_wrist_flex_link` and two links without spheres,
  so no result here says how close these came. `sphere_avoidance.py` ignores this and gives the
  first three 8 of its 41 spheres.
- The boxes are read once at the start. The arm does not avoid a box where it moves to, or one
  that appears. Only boxes are supported, and held objects have no spheres.

All methods use this unless told otherwise:

| setting | default | before |
|---|---|---|
| `SPHERES` | 1 | 0 |
| `ARM_DAMPING` | 0.1 | 0 |
| `STAND_ROOM` (judge poses by room) | 1 | 0 |
| `STAND_ROOM_WANTED` (metres) | 0.12 | unused |
| `STAND_UNLOCK` (`never`, `stuck`, `past`, `both`) | `stuck` | `never` |

Results from before this need the settings of the last column.

## Run

```bash
./view.sh bench.py wall 0 1 /dev/null stand              # one scene in RViz
./tune.sh results/base/x.jsonl 0 8 stand                 # a few scenes of all families
```

`bench.py <wall|clutter|window|island> <first seed> <count> <output> <method>... [hold]`;
`hold` keeps the gripper pointing forward.

RViz shows the shapes that avoid obstacles: the spheres of the right arm and gripper (red) and
the collision meshes of everything else. With `SPHERES=0` and in `run.py`, the arm is shown by
its collision meshes too. Self-collisions are always avoided by the meshes. Bullet splits meshes
that are not convex, which is not shown. With spheres, two small links (`NOT_AVOIDED`) avoid
nothing and are left out.

RViz needs the fixed frame `map` and two `MarkerArray` displays with durability *Transient
Local*: `/semworld/viz_marker` and `/free_space/guidance`. The guidance shows the goal (green),
the trail of the hand (orange) and of the base (light blue), where the hand is guided to
(magenta), and the pose the base was told to drive to (yellow disc and arrow). The text says
what the robot is doing: `arm` and `retract` with a locked base, `drive` with a free one.

The first run samples the reach of the arm, which takes about 11 s, and keeps it in
`arm_reach_samples.npz`. Delete that file to sample again. `build_room.py` has to be run once
too, which takes about 3 minutes and makes `arm_room_samples.npz`. Both only fit the PR2, and
the second only the height of the torso it was made at. After merging main, the compiled part
of `krrood-random-events` has to be built as well:
`python setup.py build_ext --inplace` in `krrood/krrood-random-events`.

## Results

### Final test, on scenes 800-824 and 900-914

`results/final`, made by `final_runs.sh` with settings fixed before. No run ended in a collision
violation, which with spheres does not cover the right arm. The distances to obstacles leave out
the links named above. Base travel is the median and wiggle the mean, both over all runs. Wiggle is the joint
motion that a moving average over a second does not have, in rad/s. Time is the median of the
runs that reached the goal. `before` means the settings of the last column above.

| gripper free, 100 scenes | reached | base travel | time | wiggle | closest to an obstacle |
|---|---|---|---|---|---|
| `stand` | 97 | 0.45 m | 13.1 s | 0.051 | 4.2 cm |
| `stand` before | 93 | 0.44 m | 11.7 s | 0.225 | 2.0 cm |
| `whole_body` | 99 | 1.14 m | 5.8 s | 0.035 | 4.2 cm |
| `whole_body` before | 100 | 1.17 m | 5.8 s | 0.185 | 0.7 cm |
| `stand_trace` | 97 | 0.45 m | 12.8 s | 0.051 | 4.2 cm |

| gripper forward, 60 scenes | reached | base travel | time | wiggle | closest to an obstacle |
|---|---|---|---|---|---|
| `stand` | 38 | 2.01 m | 17.8 s | 0.046 | 3.7 cm |
| `stand` before | 36 | 0.82 m | 20.1 s | 0.126 | 2.1 cm |
| `whole_body` | 42 | 1.52 m | 6.7 s | 0.031 | 4.1 cm |
| `whole_body` before | 43 | 1.63 m | 6.0 s | 0.233 | 1.9 cm |
| `stand_trace` | 39 | 1.31 m | 19.1 s | 0.037 | 3.7 cm |

- The calmer arm holds up for both methods. Spheres and damping barely change how often
  `whole_body` gets there: 99 instead of 100, and 42 instead of 43.
- The better choice of poses and the later unlocking do not clearly help. Against `stand` before,
  4 scenes are gained and none lost (p = 0.125), and 3 gained and 1 lost with the gripper
  forward (p = 0.625). On the tuning scenes it had been 41 to 51 of 60 with the gripper forward.
  These runs do not separate the two from spheres and damping.
- No difference in success between `stand` and `whole_body` is clear either (`paired.py`, the
  smallest p is 0.18), but `whole_body` takes less than half the time and reached at least as
  many scenes. With the gripper free, it drives more than twice as far.
- With the gripper forward, `stand` drives more than before, also in the scenes both reach
  (0.58 m instead of 0.45 m).
- The live field still reaches no more than a path traced through it.
- Choosing a pose blocks a control tick, which simulated time does not include. `tick_ms_max`
  in these results leaves out the first five ticks, and so the first choice. See below.

### Time in the control loop

`timing_parts.py` replays 1089 recorded states of the arm twice with each version, with nothing
else of this experiment running (i7-9700K). Median of a whole tick: 1.88 ms with Bullet. Lock
-0.01 ms, damping +0.14 ms, 4 contacts +0.04 ms, spheres +0.65 ms, of which 0.50 ms is their
distance computation in Python. All but the 4 contacts together: 2.72 ms (p99 4.46 ms instead of
3.28 ms). Leaving the arm out of the external checks of Bullet, which then are not used by the
controller, saves 0.26 ms. The base guidance of `stand` takes another 0.56 ms, 0.21 to 0.31 ms of
it the field lookup. A path lookup takes 0.03 ms.

`timing_run.py` finds the slow ticks of `stand`, which is the only method that has them:

- choosing a pose by room: 35 to 65 ms per pose, for at most 150. In the first tick of 40 of the
  final scenes, gripper free: median 181 ms, over 1 s in 8, at most 3.5 s. With the gripper
  forward: median 180 ms, over 1 s in 11, at most 7.2 s in this test and 7.5 s in a whole run.
  Failed poses repeat it. The old choice took 64 and 73 ms, at most 175 and 709 ms. These
  numbers include a new field;
- a new field to reach or to retract: 3 to 130 ms.

### One Bullet object per sphere

`bullet_sphere_detector.py` follows the collision rules, so 33 spheres are used, and gives
their contacts to the avoidance and the collision stop of Giskard. `check_bullet_spheres.py`:
191 of 192 expected contacts are found, the other is at the limit, and the distances agree
within 0.70 mm. The detector builds all of its objects again when the model changes, which
removes the spheres, so they have to be added again.

The fixed-target test in 15 poses, with conditions set before: at most 0.05 reversals per
second, at least 4 cm from obstacles with all meshes, no errors or collision stops.

| with damping 0.1 | reversals per s | closest: checked links | closest: whole arm | tick |
|---|---|---|---|---|
| Bullet | 3.97 | 3.1 cm | 3.1 cm | 1.8 ms |
| computed spheres (41) | 0.02 | 4.4 cm | 4.4 cm | 2.6 ms |
| Bullet spheres (33), 1 contact | 2.56 | 3.6 cm | 3.6 cm | 2.1 ms |
| Bullet spheres (33), 4 contacts | 0.01 | 4.4 cm | **3.8 cm** | 2.3 ms |

8, 16 and 32 contacts give the same motion as 4 up to rounding, and take 2.5 to 3.0 ms. Without
damping, 16 contacts still leave 2.56 reversals per second. **The distance condition is not
met**, because of `r_elbow_flex_link` in window 0, which the rules leave out. The whole arm is
closer than 4 cm in 1 pose, with Bullet and damping in 4.

### The real version: spheres as a collision rule, and `JointDamping`

These are not on this branch yet. The runs combined this experiment with the local branches
`sphere-collision-avoidance` and `joint-damping`; the scripts they used are next to the results
(`code`, `tuning_code`). Distances are between the exact meshes of the checked links and
obstacles. Tick times of these runs are not reliable.

`JointDamping` divides by the velocity limit of a joint, as the scaling rule of Giskard says. On
the PR2 this makes it 44 times as strong for the shoulder pan and 25 times for the shoulder lift
as the `ArmDamping` of the experiment ("old scaling"), which uses 1 rad/s for all joints. Damping
the torso as well left 12.0 instead of 10.0 cm to the target, so only the arm joints are damped.

**Wiggle test** (`results/wiggle/settle_real*.log`): weight 0.1 with 4 contacts meets the
conditions, 0.01 reversals per second and 4.4 cm for the checked links. So do 0.03 and 0.01, both
with 4.2 cm. 0.003 does not (1.55 reversals per second).

**Full motions** of `whole_body`, with 160 scenes per version. Limits set before, compared with
meshes: at most 3 fewer targets reached, no errors and no more collision stops, at most half the
wiggle, no closer to obstacles, at least half the torso movement and at most 30% more time
(medians of the scenes both reach).

| scenes | version | reached | extra time | wiggle | closest | limits |
|---|---|---|---|---|---|---|
| tuning, `results/real` | meshes | 145 | - | 0.227 | -0.1 cm | - |
| | weight 0.1 | 140 | 38% | 0.040 | 4.2 cm | not met |
| | weight 0.03 | 143 | 13% | 0.064 | 4.0 cm | met |
| | weight 0.01 | 146 | 8% | 0.101 | 4.0 cm | met |
| | old scaling, 0.1 | 145 | 5% | 0.043 | 4.0 cm | met |
| final, `results/real_final` | meshes | 142 | - | 0.222 | 0.9 cm | - |
| | **weight 0.03** | **138** | 7% | 0.055 | 4.0 cm | **not met** |
| | old scaling, 0.1 | 138 | -4% | 0.035 | 4.1 cm | not met |

- The tuning scenes (1000-1024, 1100-1114) were first the test of weight 0.1, which failed. The
  rule for the follow-up was to take the highest of 0.03 and 0.01 that meets all limits, and to
  stop if it fails on unused scenes (1200-1224, 1300-1314). **0.03 failed there by one target.**
  Only 0.03 was judged; the old scaling was there to compare.
- Final scenes, 0.03 against meshes: 1 gained, 5 lost (p = 0.22). The other limits are met, and no
  run had an error or a collision stop. Runs closer than 4 cm to an obstacle: 29 with meshes, none
  with either version with spheres.
- 4 of the 5 lost scenes have the gripper forward and stalled 1.3 to 2.4 cm from the target. In
  only 1 of the 5 did the meshes come closer than 4 cm. The old scaling loses the same 5 and one
  more, and gains 2. So the scaling alone does not explain these 5, and why they are lost is not known.

### How the settings were chosen, on tuning scenes

`results/wiggle`: full motions, and the fixed-target test with its poses (`shots.pkl`).
`results/poses`: which of 200 poses of the base the arm gets to the goal from. Room tells these
apart with an AUC of 0.90 in windows and 0.79 in clutter, the strict check with 0.71 and 0.55.
`results/base_choice` and `results/room`: when the base is unlocked, and how much room counts.

### Earlier versions

`results/version_1` and `results/version_2` hold the runs of the earlier approach on scenes that
were not used for tuning. They do not record how the base moved. `results/base` does: `base_m`
is how far it drove, `base_m_not_driving` how much of that while it was not told to drive,
`base_slow_s` how long it crept, which makes the casters of the PR2 reorient, and `base_starts`
how often it set off.

`results/held_out` is the earlier test of the locked base on new scenes, at the commit named in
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
In that version, choosing where to stand blocks a control tick for about a second, which simulated time
does not include.
