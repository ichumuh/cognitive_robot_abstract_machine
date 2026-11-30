"""
How much room the arm has from the poses the search considers in window 503, and which
of them different costs choose. A coarser grid misses the best ones.
"""
import sys
sys.argv = ["x", "wall", "0"]
import bench
from bench import *
from stand import *
base = pr2_world([], mobile=True); prepare(base, (0.65, -0.40, 0.75))
world, goal, *_ = make_scene(base, "window", 503)
boxes = boxes_of_world(world, robot_bodies_of(world))
tip = world.get_kinematic_structure_entity_by_name(TIP)
(task,), *_ = stand_and_reach(world=world, chain=KinematicChain(root=world.root, tip=tip), goal=goal, boxes=boxes, lower=DEFAULT_BOUNDS[0], upper=DEFAULT_BOUNDS[1])
ch, bm = task.chooser, task.chooser.base_map
b = base_of(world); pose0 = np.array([b[0, 3], b[1, 3], np.arctan2(b[1, 0], b[0, 0])])
cost, _ = bm.cost_to(pose0)
cells = np.argwhere(np.isfinite(cost) & (bm.clearance > BODY_RADIUS + STAND_MARGIN)); cells = cells[(cells % 2 == 0).all(1)]
rows = []
for cell in cells:
    x, y = bm.position(cell)
    if np.hypot(x - goal[0], y - goal[1]) >= 1.3: continue
    for yaw in YAWS:
        carry = ch.carry_position(x, y, yaw); hc = ch._hand_cell(carry)
        if not ch.hand.free[tuple(hc)] or np.abs(ch.hand.lower + ch.hand.spacing * hc - carry).max() > 0.1: continue
        if not ch._hand_gets_there(x, y, yaw, carry, False): continue
        drive = cost[tuple(cell)] + TURN_COST * abs((yaw - pose0[2] + np.pi) % (2 * np.pi) - np.pi)
        rows.append((x, y, yaw, drive, ch.room.room(boxes, (x, y, yaw), goal)))
rows = np.array(rows)
print("start", pose0.round(2), "usable poses", len(rows), "with a way", int((rows[:, 4] >= 0).sum()))
show = lambda r: f"x {r[0]:.2f} y {r[1]:+.2f} yaw {np.degrees(r[2]):+4.0f} drive {r[3]:.2f} room {100 * r[4]:.1f} cm"
for x in sorted(set(rows[:, 0].round(2))):
    part = rows[rows[:, 0].round(2) == x]; print("  best room at", show(part[part[:, 4].argmax()]))
for x, y, yaw in ((0.6, 0.3, 0.0), (0.6, 0.2, 0.0)):
    m = (abs(rows[:, 0] - x) < .03) & (abs(rows[:, 1] - y) < .03) & (abs(rows[:, 2] - yaw) < .01)
    print("pose", [show(r) for r in rows[m]] or f"({x}, {y}) is not usable; room {100 * ch.room.room(boxes, (x, y, yaw), goal):.1f} cm")
for wanted, weight in ((0.08, 20), (0.08, 40), (0.12, 20)):
    total = rows[:, 3] + weight * np.maximum(0, wanted - rows[:, 4]); total[rows[:, 4] < 0] = np.inf
    print(f"wanted {wanted} cost {weight}: chooses", show(rows[total.argmin()]), f"total {total.min():.2f}")
