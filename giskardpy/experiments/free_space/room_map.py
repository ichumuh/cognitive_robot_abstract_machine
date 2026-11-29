"""How much room the arm has at different distances from window 503."""
import sys
sys.argv=["x","wall","0"]
import bench
from bench import *
from stand import *
import stand
base = pr2_world([], mobile=True); prepare(base, (0.65, -0.40, 0.75))
world, goal, *_ = make_scene(base, "window", 503)
boxes = boxes_of_world(world, robot_bodies_of(world))
tip = world.get_kinematic_structure_entity_by_name(TIP)
(task,), *_ = stand_and_reach(world=world, chain=KinematicChain(root=world.root, tip=tip), goal=goal, boxes=boxes, lower=DEFAULT_BOUNDS[0], upper=DEFAULT_BOUNDS[1])
ch = task.chooser
print("goal", goal.round(2), "boxes", [(b.root_T_box[:3,3].round(2).tolist(), b.size.round(2).tolist()) for b in boxes])
print("start", base_of(world)[:2,3].round(2))
print("best room over y and heading (and where), by x:")
for x in np.arange(-0.2, 0.66, 0.1):
    best = max(((ch.room.room(boxes, (x, y, yaw), goal), round(float(y),1), round(float(np.degrees(yaw)))) for y in np.arange(-0.8, 0.9, 0.2) for yaw in YAWS if abs(yaw) < 1.3 and ch._hand_gets_there(x, y, yaw, ch.carry_position(x, y, yaw), False)), default=None)
    print(f"  x {x:.1f}", best)
