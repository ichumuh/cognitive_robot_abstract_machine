"""Stands in for RViz: checks that each shown run has markers whose frames are all in tf."""
import sys, time, collections
import numpy as np, rclpy
from rclpy.qos import QoSProfile, DurabilityPolicy
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import MarkerArray, Marker
rclpy.init(); node = rclpy.create_node("check_view")
buffer = Buffer(); TransformListener(buffer, node)
latched = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
world, clears, runs = {}, 0, collections.OrderedDict()
def on_world(m):
    global clears
    for x in m.markers:
        if x.action == Marker.DELETEALL: world.clear(); clears += 1
        else: world[(x.ns, x.id)] = x
def on_guidance(m):
    text = next(x.text for x in m.markers if x.type == Marker.TEXT_VIEW_FACING)
    title = text.split("\n")[0].split(": ")[0]
    r = runs.setdefault(title, dict(n=0, kinds=set(), frames=set(), trail=0, tips=[], times=[], end=None, bad=None, markers=0))
    r["n"] += 1; r["times"].append(time.time())
    for x in m.markers:
        if x.action == Marker.DELETEALL: continue
        r["kinds"].add((x.id, x.type)); r["frames"].add(x.header.frame_id)
        if x.id == 3: r["trail"] = len(x.points) // 2
    frame = next(iter(r["frames"]))
    tip = [f for f in {x.header.frame_id for x in world.values()} if f.endswith("r_gripper_palm_link")]
    if tip and buffer.can_transform(frame, tip[0], Time()):
        t = buffer.lookup_transform(frame, tip[0], Time()).transform.translation
        r["tips"].append((t.x, t.y, t.z))
    if ": " in text:
        r["end"] = text.split(": ")[1]; r["markers"] = len(world)
        r["bad"] = [f for f in {x.header.frame_id for x in world.values()} if not buffer.can_transform(frame, f, Time())]
        r["boxes"] = sorted(ns for ns, i in world if any(b in ns for b in ("panel", "middle", "island", "mover")))
node.create_subscription(MarkerArray, "/semworld/viz_marker", on_world, latched)
node.create_subscription(MarkerArray, "/free_space/guidance", on_guidance, latched)
end = time.time() + float(sys.argv[1])
while time.time() < end: rclpy.spin_once(node, timeout_sec=0.05)
print("clears", clears)
by_type = lambda kind: [x for x in world.values() if x.type == kind]
names = lambda markers: sorted({x.header.frame_id.split("/")[-1] for x in markers})
spheres = by_type(Marker.SPHERE)
print("last world:", len(spheres), "spheres on", names(spheres))
print("   their diameters in cm", sorted(round(100 * x.scale.x, 1) for x in spheres)[::8], "colors", {(round(x.color.r, 2), round(x.color.g, 2), round(x.color.b, 2), x.color.a) for x in spheres})
print("  ", len(by_type(Marker.MESH_RESOURCE)), "meshes, of the right arm:", [n for n in names(by_type(Marker.MESH_RESOURCE)) if n.startswith("r_")])
print("  ", len(by_type(Marker.CUBE)), "boxes on", names(by_type(Marker.CUBE)))
for title, r in runs.items():
    tips = np.array(r["tips"])
    print(title, "|", r["end"], "| messages", r["n"], "seconds", round(r["times"][-1] - r["times"][0], 1),
          "| ids", sorted(i for i, _ in r["kinds"]), "frames", r["frames"], "trail", r["trail"],
          "| world markers", r["markers"], "boxes", r.get("boxes"), "unresolved", r["bad"],
          "| palm travel m", round(float(np.linalg.norm(np.diff(tips, axis=0), axis=1).sum()), 2) if len(tips) > 1 else None)
