"""Checks SphereChecks against the computed distances of the spheres, while the robot moves."""
import pickle, sys
sys.argv = ["check_bullet_spheres.py", "wall", "0"]
import bench
from bench import *
from bullet_sphere_detector import SphereChecks, mesh_contacts
from sphere_avoidance import SPHERES, box_distances

base = pr2_world([], mobile=True)
difference, count, missing, extra, meshes_equal = 0.0, 0, 0, 0, True
for shot in pickle.load(open("results/wiggle/shots.pkl", "rb")):
    world, *_ = make_scene(base, shot["family"], shot["seed"])
    bodies, boxes = robot_bodies_of(world), boxes_of_world(world, robot_bodies_of(world))
    reference = deepcopy(world)
    SphereChecks(world, world.get_semantic_annotations_by_type(AbstractRobot)[0], 16)
    for w in (world, reference):
        w.state.positions[:] = shot["q"]; w.notify_state_change(); w.collision_manager.update_collision_matrix()
    found = {}
    for c in world.collision_manager.compute_collisions().contacts:
        if (c.body_a in bodies) != (c.body_b in bodies):
            found.setdefault(str((c.body_a if c.body_a in bodies else c.body_b).name).split("/")[-1], []).append(c.distance)
    matrix = world.collision_manager.collision_matrix
    for name, spheres in json.loads(SPHERES.read_text()).items():
        body, s = world.get_body_by_name(name), np.array(spheres)
        distances = {c.distance for c in matrix.collision_checks
                     if body in (c.body_a, c.body_b) and (c.body_a in bodies) != (c.body_b in bodies)}
        if not distances:
            # the rules of the robot leave this link out
            assert name not in found, name
            continue
        centers = (world.compute_forward_kinematics_np(world.root, body) @ np.c_[s[:, :3], np.ones(len(s))].T).T[:, :3]
        expected = box_distances(centers, boxes)[0] - s[:, 3:]
        [limit] = distances
        # Bullet also returns some contacts that are a little further away
        got = np.array(found.get(name, []))
        expected, got = np.sort(expected[expected < limit]), np.sort(got[got < limit])
        count += len(expected)
        if len(expected) != len(got):
            missing += max(0, len(expected) - len(got)); extra += max(0, len(got) - len(expected))
            print("  ", shot["family"], shot["seed"], name, "expected", len(expected), "got", len(got), "at the limit:", expected[-1:], got[-1:])
        elif len(got):
            difference = max(difference, float(np.abs(expected - got).max()))
    key = lambda c: (str(c.body_a.name), str(c.body_b.name))
    a = sorted((*key(c), round(c.distance, 6)) for c in mesh_contacts(world))
    b = sorted((*key(c), round(c.distance, 6)) for c in reference.collision_manager.compute_collisions().contacts)
    meshes_equal &= a == b
print(f"{count} sphere contacts, missing {missing}, extra {extra}, largest difference {1000 * difference:.2f} mm; mesh contacts as without spheres: {meshes_equal}")
