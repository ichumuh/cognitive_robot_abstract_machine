"""
Prototype: a Cartesian position task that follows a cost-to-go field.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from geodesic_field import GeodesicField
from giskardpy.motion_statechart.graph_node import MotionNodeArtifacts
from giskardpy.motion_statechart.mixins import (
    HasCruiseVelocityParameter,
    HasGoalPointParameter,
)
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianTask
from krrood.symbolic_math.symbolic_math import VariableParameters
from krrood_spatial_math.spatial_types import Point3


@dataclass(eq=False, repr=False, kw_only=True)
class FreeSpaceCartesianPosition(
    CartesianTask, HasGoalPointParameter, HasCruiseVelocityParameter
):
    """Moves the tip to the goal point along the descent of a cost-to-go field."""

    geodesic_field: GeodesicField
    """The field over the world root, whose goal is :attr:`goal_point`."""

    root_P_target: Point3 = field(init=False, repr=False)
    """Point in the direction of descent, as far away as the cost to go."""

    @property
    def goal_reference_frame(self):
        return self.goal_point.reference_frame

    def set_up(self) -> None:
        super().set_up()
        self.root_P_target = Point3.create_with_variables("free_space_target")
        self.root_P_target.reference_frame = self.kinematic_chain.root
        self.context.float_variable_data.register_expression(
            expression=self.root_P_target
        )
        self.context.float_variable_data.set_value(
            expression=self.root_P_target, value=self.geodesic_field.goal
        )

    def build_artifacts(self) -> MotionNodeArtifacts:
        artifacts = MotionNodeArtifacts()
        root_P_tip = self.context.world.compose_forward_kinematics_expression(
            self.kinematic_chain.root, self.kinematic_chain.tip
        ).position
        artifacts.geometry.add_point_goal_constraints(
            frame_P_goal=self.root_P_target,
            frame_P_current=root_P_tip,
            cruise_velocity=self.cruise_velocity,
            quadratic_weight=self.weight,
        )
        root_P_goal = self.root_T_goal_reference_frame @ self.goal_point
        artifacts.error = root_P_goal.euclidean_distance(root_P_tip)
        return artifacts

    def on_tick(self):
        world = self.context.world
        x = world.transform(
            self.kinematic_chain.tip.global_pose, world.root
        ).to_np()[:3, 3]
        direction, cost = self.geodesic_field.lookup(x)
        self.context.float_variable_data.set_value(
            expression=self.root_P_target, value=x + direction * cost
        )
        return None
