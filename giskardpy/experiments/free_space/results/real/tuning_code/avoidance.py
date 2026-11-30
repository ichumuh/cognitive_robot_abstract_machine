"""
Ways to avoid collisions and to calm the arm, to compare how much it wiggles.

Chosen by environment variables, so that every method can be run with them:
AVOID_CONTACTS  how many contacts every link of the arm avoids, instead of 1
FIELD_SMOOTHING seconds over which the direction the hand is guided in is averaged
ARM_DAMPING     weight of keeping the velocity of every arm joint at zero
SPHERES         if 1, the arm avoids boxes by its spheres instead of by Bullet
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from giskardpy.motion_statechart.graph_node import MotionNodeArtifacts, Task
from giskardpy.motion_statechart.tasks.collision_avoidance import ExternalCollisionAvoidance, SelfCollisionAvoidance
from giskardpy.motion_statechart.weights import VelocityScale
from semantic_digital_twin.collision_checking.collision_matrix import MaxAvoidedCollisionsOverride
from sphere_avoidance import AvoidanceWithoutArm, SphereAvoidance
from wiggle import arm_columns

CONTACTS = int(os.environ.get("AVOID_CONTACTS", 0))
FIELD_SMOOTHING = float(os.environ.get("FIELD_SMOOTHING", 0))
ARM_DAMPING = float(os.environ.get("ARM_DAMPING", 0.1))
SPHERES = os.environ.get("SPHERES", "1") == "1"
REAL_AVOIDANCE = os.environ.get("REAL_AVOIDANCE", "0") == "1"  # the spheres of the robot and JointDamping of the arm
REAL_DAMPING = float(os.environ.get("REAL_DAMPING", 0.1))  # 0 uses ARM_DAMPING with its old scaling instead
if REAL_AVOIDANCE:
    SPHERES = False
    if REAL_DAMPING:
        ARM_DAMPING = 0.0


def arm_bodies(world, robot):
    """:return: The bodies of the right arm with collisions, without the gripper."""
    arm = robot.mobile_base.torso.right_arm
    return set(arm.bodies_with_collision) - set(arm.end_effector.bodies_with_collision)


def set_contacts(world, robot, count=CONTACTS):
    if count:
        with world.modify_world():
            world.collision_manager.extend_max_avoided_bodies_rules(
                [MaxAvoidedCollisionsOverride(count, bodies=arm_bodies(world, robot))])


def avoidance_nodes(robot, boxes, spheres=SPHERES, **sphere_arguments):
    """:return: The nodes avoiding collisions, chosen by the options."""
    if not spheres:
        return [ExternalCollisionAvoidance(robot=robot), SelfCollisionAvoidance(robot=robot)]
    return [AvoidanceWithoutArm(robot=robot), SphereAvoidance(boxes=boxes, **sphere_arguments), SelfCollisionAvoidance(robot=robot)]


@dataclass(eq=False, repr=False, kw_only=True)
class ArmDamping(Task):
    """Keeps the joints of the arm still, as far as nothing else wants them to move."""

    damping_weight: float
    damps_torso: bool = True

    def build_artifacts(self) -> MotionNodeArtifacts:
        artifacts = MotionNodeArtifacts()
        for name in arm_columns(self.context.world)[1]:
            if name.startswith("torso") and not self.damps_torso:
                continue
            connection = self.context.world.get_connection_by_name(name)
            artifacts.constraints.add_velocity_eq_constraint(
                name=f"damping_{name}", velocity_goal=0, quadratic_weight=self.damping_weight,
                task_expression=connection.dof.variables.position, velocity_scale=VelocityScale.JOINT)
        return artifacts


class SmoothedDirection:
    """Averages the directions of a field over time, except right before the goal."""

    def __init__(self, seconds, tick_seconds=0.05):
        self.keep = float(np.exp(-tick_seconds / seconds)) if seconds > 0 else 0.0
        self.direction = None

    def __call__(self, direction, cost):
        if self.keep == 0.0 or self.direction is None or cost < 0.05:
            self.direction = direction
            return direction
        mixed = self.keep * self.direction + (1 - self.keep) * direction
        norm = np.linalg.norm(mixed)
        self.direction = mixed / norm if norm > 1e-3 else direction
        return self.direction
