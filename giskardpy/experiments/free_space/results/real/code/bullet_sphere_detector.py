"""
Lets the collision detector of a world check the spheres of the arm against obstacles one
by one, so that everything behind it works as it does for meshes.

Every sphere is an object of its own in Bullet, because Bullet returns one contact for
each pair of objects. Self-collisions are still checked by the meshes.
"""
from __future__ import annotations

import json

import giskardpy_bullet_bindings as bullet
import numpy as np
from uuid import uuid4

from semantic_digital_twin.collision_checking.collision_detector import ClosestPoints, CollisionCheckingResult
from semantic_digital_twin.collision_checking.collision_matrix import (
    CollisionCheck, CollisionMatrix, MaxAvoidedCollisionsOverride)
from semantic_digital_twin.collision_checking.pybullet_collision_detector import (
    create_compound_shape, create_object, create_sphere_shape)
from sphere_avoidance import SPHERES


def mesh_contacts(world):
    """:return: The contacts between the meshes, without telling the avoidance about them."""
    detector = world.collision_manager.collision_detector
    in_force = world.collision_manager.collision_matrix
    if getattr(world, "_exact_of", None) is not in_force:
        # the same checks without the spheres of the rules
        world._exact_of, world._exact_matrix = in_force, CollisionMatrix(set(in_force.collision_checks))
    return type(detector).check_collisions(detector, world._exact_matrix).contacts


def unchecked_arm_matrix(world, robot, distance=0.15):
    """
    :return: Checks between obstacles and the links of the right arm that the collision
        rules of the robot leave out, such as the elbow of the PR2.
    """
    bodies = set(robot.bodies_with_collision)
    checked = {body for check in world.collision_manager.collision_matrix.collision_checks
               if (check.body_a in bodies) != (check.body_b in bodies) for body in (check.body_a, check.body_b)}
    arm = set(robot.mobile_base.torso.right_arm.bodies_with_collision) - checked
    obstacles = [body for body in world.bodies_with_collision if body not in bodies]
    return CollisionMatrix({CollisionCheck.create_and_validate(a, b, distance) for a in arm for b in obstacles
                            if str(a.name).split("/")[-1].startswith("r_")})


class SphereChecks:
    """Replaces what one detector does for a world. The world must not change its model."""

    def __init__(self, world, robot, contacts):
        self.world, self.detector = world, world.collision_manager.collision_detector
        all_spheres = json.loads(SPHERES.read_text())
        # this makes the detector build all of its objects again, so it has to come first
        with world.modify_world():
            world.collision_manager.extend_max_avoided_bodies_rules([MaxAvoidedCollisionsOverride(
                contacts, bodies={world.get_body_by_name(name) for name in all_spheres})])
        self.robot_bodies = set(robot.bodies_with_collision)
        order = {body: n for n, body in enumerate(world.bodies_with_collision)}
        self.objects, self.rows, self.body_of, self.spheres_of = [], [], {}, {}
        for name, spheres in all_spheres.items():
            body = world.get_body_by_name(name)
            for x, y, z, radius in spheres:
                body_T_sphere = np.eye(4)
                body_T_sphere[:3, 3] = x, y, z
                shape = create_compound_shape([(bullet.Transform.from_np(body_T_sphere), create_sphere_shape(2 * radius))])
                sphere = create_object(uuid4(), shape)
                self.detector.kineverse_world.add_collision_object(sphere)
                self.objects.append(sphere)
                self.rows.append(order[body])
                self.body_of[sphere.name] = body
                self.spheres_of.setdefault(body, []).append(sphere)
        self.rows = np.array(self.rows)
        self.matrix = self.query = None
        self.detector.sync_world_state = self.sync_world_state
        self.detector.check_collisions = self.check_collisions
        self.sync_world_state()

    def sync_world_state(self):
        type(self.detector).sync_world_state(self.detector)
        transforms = np.asarray(self.detector.get_all_collision_fks()).reshape(-1, 4, 4)
        bullet.batch_set_transforms(self.objects, transforms[self.rows].reshape(-1, 4))

    def _query_of(self, matrix):
        query = {}
        for check in matrix.collision_checks:
            a, b = check.body_a, check.body_b
            is_external = (a in self.robot_bodies) != (b in self.robot_bodies)
            objects = self.detector.body_to_bullet_object
            for object_a in self.spheres_of.get(a, [objects[a]]) if is_external else [objects[a]]:
                for object_b in self.spheres_of.get(b, [objects[b]]) if is_external else [objects[b]]:
                    query[object_a, object_b] = check.distance
        return query

    def _body(self, name):
        return self.body_of.get(name) or self.world.get_kinematic_structure_entity_by_id(name)

    def check_collisions(self, matrix):
        if matrix is not self.matrix:
            self.matrix, self.query = matrix, self._query_of(matrix)
        return CollisionCheckingResult([
            ClosestPoints(body_a=self._body(c.obj_a.name), body_b=self._body(c.obj_b.name), distance=c.contact_distance,
                          root_P_point_on_body_a=c.map_P_pa, root_P_point_on_body_b=c.map_P_pb,
                          root_V_contact_normal_from_b_to_a=c.world_V_n)
            for c in self.detector.kineverse_world.get_closest_filtered_map_batch(self.query)])
