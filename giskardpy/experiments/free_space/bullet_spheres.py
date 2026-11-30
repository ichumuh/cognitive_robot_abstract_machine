"""Compares one Bullet object per sphere with the distances of sphere_avoidance.py, in the poses of settle.py."""
import sys, json, time, pickle, uuid as U
sys.argv = ["x", "wall", "0"]
import bench
from bench import *
from sphere_avoidance import SPHERES, box_distances
import giskardpy_bullet_bindings as bullet
from semantic_digital_twin.collision_checking.pybullet_collision_detector import create_sphere_shape, create_object, create_shape_from_body
base = pr2_world([], mobile=True)
spheres = json.loads(SPHERES.read_text())
errors, normals_off, per_pair, t_bullet, t_numpy, checks = [], [], [], [], [], 0
for shot in pickle.load(open("results/wiggle/shots.pkl", "rb")):
    world, *_ = make_scene(base, shot["family"], shot["seed"])
    world.state.positions[:] = shot["q"]; world.notify_state_change()
    bodies = robot_bodies_of(world)
    obstacles = [b for b in world.bodies_with_collision if b not in bodies]
    boxes = boxes_of_world(world, bodies)
    kw = bullet.KineverseWorld()
    objs, centers, radii, links = [], [], [], []
    for name, ss in spheres.items():
        for x, y, z, r in ss:
            o = create_object(U.uuid4(), create_sphere_shape(2 * r), bullet.Transform.identity()); kw.add_collision_object(o)
            objs.append(o); centers.append([x, y, z, 1]); radii.append(r); links.append(world.get_body_by_name(name))
    obs = []
    for b in obstacles:
        o = create_shape_from_body(b); kw.add_collision_object(o)
        o.transform = bullet.Transform.from_np(world.compute_forward_kinematics_np(world.root, b)); obs.append(o)
    P = np.array([(world.compute_forward_kinematics_np(world.root, b) @ c)[:3] for b, c in zip(links, centers)])
    Ts = np.repeat(np.eye(4)[None], len(P), 0); Ts[:, :3, 3] = P
    query = {(s, o): 0.15 for s in objs for o in obs}; checks = len(query)
    def ask():
        for s, t in zip(objs, Ts): s.transform = bullet.Transform.from_np(t)
        return kw.get_closest_filtered_map_batch(query)
    ask()
    for _ in range(30):
        t = time.perf_counter(); result = ask(); t_bullet.append(1e3 * (time.perf_counter() - t))
        t = time.perf_counter(); d, n = box_distances(P, boxes); t_numpy.append(1e3 * (time.perf_counter() - t))
    d = d - np.array(radii)[:, None]
    si, oi = {s.name: k for k, s in enumerate(objs)}, {o.name: k for k, o in enumerate(obs)}
    seen = {}
    for c in result:
        a, b, flip = (c.obj_a.name, c.obj_b.name, 1) if c.obj_a.name in si else (c.obj_b.name, c.obj_a.name, -1)
        i, j = si[a], oi[b]
        seen[i, j] = seen.get((i, j), 0) + 1
        if d[i, j] < 0.15:
            errors.append(abs(c.contact_distance - d[i, j])); normals_off.append(abs(float(flip * np.asarray(c.world_V_n)[:3] @ n[i, j])))
    missed = sum((i, j) not in seen for i, j in zip(*np.where(d < 0.145)))
    per_pair += list(seen.values())
    if missed: print(shot["family"], shot["seed"], "missed", missed)
e = 1e3 * np.array(errors)
print(f"{len(e)} sphere-obstacle pairs closer than 15 cm in 15 poses; results per pair {set(per_pair)}")
print(f"distance difference in mm: median {np.median(e):.3f}, max {e.max():.3f}; smallest |cosine| between normals {min(normals_off):.5f}")
print(f"time in ms, distances only: bullet incl. setting the transforms {np.median(t_bullet):.3f} (last scene {checks} pairs), numpy {np.median(t_numpy):.3f}")
