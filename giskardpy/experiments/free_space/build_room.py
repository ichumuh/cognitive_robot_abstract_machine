"""Samples the arm poses of arm_room.py and reports how well they are linked."""
import sys, time
sys.argv = ["build_room.py", "wall", "0"]
import bench
from bench import *
import os
os.environ["STAND_ROOM"] = "0"
from pose_data import carrying
from arm_room import ArmRoom, arm_points
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix

base = pr2_world([], mobile=True)
prepare(base, (0.65, -0.40, 0.75))
carrying(base)
tip = base.get_kinematic_structure_entity_by_name(TIP)
t = time.time()
import arm_room
if arm_room.FILE.exists():
    saved = dict(np.load(arm_room.FILE))
    if "carry" not in saved:
        np.savez_compressed(arm_room.FILE, **saved, carry=arm_points(base, tip))
room = ArmRoom.of(base, tip, hold=False, carry=arm_points(base, tip))
n = len(room.points)
rows = np.repeat(np.arange(n), room.neighbours.shape[1]); cols = room.neighbours.ravel(); ok = cols >= 0
count, labels = connected_components(csr_matrix((np.ones(ok.sum()), (rows[ok], cols[ok])), shape=(n, n)), directed=False)
print(f"{n} poses in {time.time() - t:.0f} s, {ok.mean() * room.neighbours.shape[1]:.1f} links each, {count} parts, largest {np.bincount(labels).max() / n:.3f}, start is {100 * room.start_distance:.1f} cm from a sample")
