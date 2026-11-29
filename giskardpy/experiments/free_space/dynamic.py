"""
An obstacle appears on the shortest route after a second, such as one that was just perceived.

Usage: dynamic.py <family> <first scene> <number of scenes> <output.jsonl> <method>... [rviz]
"""
from bench import *
from semantic_digital_twin.world_description.connections import Connection6DoF
from scenes import Box, Scale, ShapeCollection, Body, PrefixedName, T

APPEARS_AT = 20
AWAY = np.array([0.0, 0.0, 6.0])


def add_mover(world, size):
    with world.modify_world():
        body = Body(name=PrefixedName("mover"), collision=ShapeCollection(shapes=[Box(scale=Scale(*size))]))
        world.add_connection(Connection6DoF.create_with_dofs(world=world, parent=world.root, child=body))
    place(world, AWAY)


def place(world, position):
    connection = world.get_body_by_name("mover").parent_connection
    connection.origin = T.from_xyz_rpy(*map(float, position), reference_frame=world.root)
    world.notify_state_change()


def dynamic_scene(base, family, seed):
    """:return: A scene whose shortest route is blocked by the mover, but which stays solvable."""
    lower, upper = BOUNDS.get(family, DEFAULT_BOUNDS)
    rng = np.random.default_rng([seed, 99])
    for offset in range(40):
        world, goal, _, _ = make_scene(base, family, 1000 + 40 * seed + offset)
        boxes = boxes_of_world(world, robot_bodies_of(world))
        start = tip_of(world)
        make = lambda obstacles: GeodesicField(boxes=obstacles, lower=lower, upper=upper, goal=goal, spacing=SPACING,
                                               hard_clearance=HARD, soft_clearance=HARD + 1e-3)
        before = make(boxes).trace(start)
        size = rng.uniform(0.15, 0.35, 3)
        travelled = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(before, axis=0), axis=1))])
        position = before[np.searchsorted(travelled, 0.65 * travelled[-1])]
        mover = ObstacleBox(root_T_box=np.block([[np.eye(3), position[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]), size=size)
        if mover.signed_distance(start[None])[0] < 0.35 or mover.signed_distance(goal[None])[0] < HARD + 0.04:
            continue
        after = make(boxes + [mover]).trace(start)
        if after is None:
            continue
        add_mover(world, size)
        return world, goal, position, after
    raise RuntimeError("no scene found")


if __name__ == "__main__":
    family, first, count, output = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    methods = [a for a in sys.argv[5:] if a != "rviz"]
    if not methods or set(methods) - set(METHODS):
        sys.exit(f"expected some of {sorted(METHODS)}")
    lower, upper = BOUNDS.get(family, DEFAULT_BOUNDS)
    base = pr2_world([], mobile=True)
    prepare(base, (0.65, -0.40, 0.75))
    with open(output, "a") as file:
        for seed in range(first, first + count):
            world, goal, position, shortest = dynamic_scene(base, family, seed)
            initial = configuration_of(world)
            for method in methods:
                trial = deepcopy(world)
                restore(trial, initial)
                info = {}

                def appear(w, tick):
                    if tick != APPEARS_AT:
                        return
                    place(w, position)
                    assert np.allclose(w.get_body_by_name("mover").global_pose.to_np()[:3, 3], position, atol=1e-6)
                    mover = [b for b in boxes_of_world(w, robot_bodies_of(w)) if np.allclose(b.root_T_box[:3, 3], position)]
                    info["hand_to_mover_cm"] = round(100 * float(mover[0].signed_distance(tip_of(w)[None])[0]), 1)
                try:
                    result = execute_method(trial, method, goal, lower=lower, upper=upper, before_tick=appear,
                                            title=f"appearing obstacle, {family} {seed} {method}")
                except Exception as error:
                    result = dict(outcome=f"EXC {type(error).__name__}", message=str(error)[:200])
                result = dict(family=f"appearing {family}", seed=seed, hold=False, method=method,
                              shortest=round(length_of(shortest), 3), shortest_top=round(float(shortest[:, 2].max()), 3)) | result | info
                file.write(json.dumps(result) + "\n"); file.flush()
                print(json.dumps(result), flush=True)
