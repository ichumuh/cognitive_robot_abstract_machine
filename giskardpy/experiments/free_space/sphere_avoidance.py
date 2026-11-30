"""Collision avoidance with one constraint for each pair of a sphere of the arm and a close box."""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from giskardpy.motion_statechart.graph_node import MotionNodeArtifacts
from giskardpy.motion_statechart.mixins import HasCruiseVelocityParameter
from giskardpy.motion_statechart.graph_node import Task
from giskardpy.motion_statechart.tasks.collision_avoidance import (
    ExternalCollisionAvoidance, _ExternalCollisionAvoidanceTask)
from giskardpy.motion_statechart.weights import DefaultWeights, VelocityScale
import krrood.symbolic_math.symbolic_math as sm
from krrood.symbolic_math.symbolic_math import FloatVariable
from krrood_spatial_math.spatial_types import Point3, Vector3

SPHERES = Path(__file__).with_name("arm_spheres.json")
NOT_AVOIDED = ("r_upper_arm_roll_link", "r_wrist_roll_link")
"""
Links with neither spheres nor contacts of Bullet, because they are in a collision group
with links that have spheres.
"""
NOTICE = 0.05
"""How much further than the buffer away a box is already avoided, as for Bullet."""


def box_distances(points, boxes):
    """:return: The signed distances of points to boxes, and their gradients."""
    distances, normals = [], []
    for box in boxes:
        R, t, half = box.root_T_box[:3, :3], box.root_T_box[:3, 3], box.size / 2
        local = (points - t) @ R
        q = np.abs(local) - half
        outside = np.maximum(q, 0)
        length = np.linalg.norm(outside, axis=1)
        inside = np.eye(3)[q.argmax(1)]
        gradient = np.where((length > 1e-9)[:, None], outside / np.maximum(length, 1e-9)[:, None], inside)
        normals.append((gradient * np.where(local < 0, -1, 1)) @ R.T)
        distances.append(np.where(length > 1e-9, length, q.max(1)))
    return np.array(distances).T, np.array(normals).transpose(1, 0, 2)


@dataclass(eq=False, repr=False, kw_only=True)
class SphereAvoidance(Task, HasCruiseVelocityParameter):
    boxes: list
    boxes_per_sphere: int = 3
    arm_buffer: float = 0.05
    gripper_buffer: float = 0.10
    """The buffers of the PR2 for Bullet."""
    weight_per_constraint: float = float(DefaultWeights.WEIGHT_COLLISION_AVOIDANCE)
    start: int = field(default=0, init=False)

    def build_artifacts(self):
        artifacts = MotionNodeArtifacts()
        world, data = self.context.world, self.context.float_variable_data
        self.kept = min(self.boxes_per_sphere, len(self.boxes))
        self.bodies, self.centers, self.radii, self.buffers = [], [], [], []
        self.start = len(data.data)
        for name, spheres in json.loads(SPHERES.read_text()).items():
            body = world.get_body_by_name(name)
            root_T_body = world.compose_forward_kinematics_expression(world.root, body)
            for index, (x, y, z, radius) in enumerate(spheres):
                buffer = self.gripper_buffer if "gripper" in name else self.arm_buffer
                self.bodies.append(body); self.centers.append((x, y, z, 1.0)); self.radii.append(radius); self.buffers.append(buffer)
                center = root_T_body @ Point3(x, y, z, reference_frame=body)
                for rank in range(self.kept):
                    label = f"{name}_{index}_{rank}"
                    normal = Vector3.create_with_variables(f"sphere_normal_{label}")
                    normal.reference_frame = world.root
                    distance = FloatVariable(f"sphere_distance_{label}")
                    data.register_expression(expression=normal)
                    data.register_expression(expression=distance)
                    artifacts.constraints.add_inequality_constraint(
                        name=f"sphere_{label}", cruise_velocity=self.cruise_velocity, velocity_scale=VelocityScale.TRANSLATION,
                        lower_error=buffer - distance, upper_error=float("inf"),
                        quadratic_weight=sm.if_eq_zero(normal.norm(), if_result=0, else_result=self.weight_per_constraint),
                        task_expression=normal @ center.vector3)
        self.count = len(self.radii)
        self.centers, self.radii, self.buffers = np.array(self.centers), np.array(self.radii), np.array(self.buffers)
        self.width = (len(data.data) - self.start) // (self.count * self.kept)
        assert self.width == 4, self.width
        self._update()
        return artifacts

    def _update(self):
        world = self.context.world
        transforms = {body: world.compute_forward_kinematics_np(world.root, body) for body in set(self.bodies)}
        points = np.array([(transforms[b] @ c)[:3] for b, c in zip(self.bodies, self.centers)])
        distances, normals = box_distances(points, self.boxes)
        distances = distances - self.radii[:, None]
        nearest = np.argsort(distances, axis=1)[:, :self.kept]
        rows = np.arange(self.count)[:, None]
        distances, normals = distances[rows, nearest], normals[rows, nearest]
        far = distances > self.buffers[:, None] + NOTICE
        block = np.concatenate([np.where(far[..., None], 0.0, normals), np.where(far, 100.0, distances)[..., None]], -1)
        self.context.float_variable_data.data[self.start:self.start + block.size] = block.ravel()

    def on_tick(self):
        self._update()
        return None


@dataclass(eq=False, repr=False, kw_only=True)
class _WithoutArmTask(_ExternalCollisionAvoidanceTask):
    """Leaves the links that have spheres to them."""

    def _groups_avoiding_external_collisions(self):
        names = set(json.loads(SPHERES.read_text()))
        return [g for g in super()._groups_avoiding_external_collisions()
                if not names & {str(b.name).split("/")[-1] for b in [g.root, *g.bodies]}]


@dataclass(eq=False, repr=False, kw_only=True)
class AvoidanceWithoutArm(ExternalCollisionAvoidance):
    def _create_task(self):
        return _WithoutArmTask(name=f"{self.name}/task", robot=self.robot, cruise_velocity=self.cruise_velocity,
                               buffer_zone_scaling=self.buffer_zone_scaling)
