"""Worlds the prototype is tried in."""
from __future__ import annotations
import numpy as np
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix as T
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.pr2 import PR2, PR2Joint
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

TIP = "r_gripper_tool_frame"
START = {
    PR2Joint.RIGHT_ELBOW_FLEX: -1.29610152504, PR2Joint.RIGHT_FOREARM_ROLL: -0.0301682323805,
    PR2Joint.RIGHT_SHOULDER_LIFT: 1.20324921318, PR2Joint.RIGHT_SHOULDER_PAN: -0.73456435706,
    PR2Joint.RIGHT_UPPER_ARM_ROLL: -0.70790051778, PR2Joint.RIGHT_WRIST_FLEX: -0.10001,
    PR2Joint.RIGHT_WRIST_ROLL: 0.258268529825, PR2Joint.LEFT_ELBOW_FLEX: -1.29610152504,
    PR2Joint.LEFT_FOREARM_ROLL: 0.0301682323805, PR2Joint.LEFT_SHOULDER_LIFT: 1.20324921318,
    PR2Joint.LEFT_SHOULDER_PAN: 0.73456435706, PR2Joint.LEFT_UPPER_ARM_ROLL: 0.70790051778,
    PR2Joint.LEFT_WRIST_FLEX: -0.1001, PR2Joint.LEFT_WRIST_ROLL: -0.258268529825,
    PR2Joint.TORSO_LIFT: 0.2, PR2Joint.HEAD_PAN: 0, PR2Joint.HEAD_TILT: 0,
}

def add_boxes(world, boxes):
    """boxes: (name, center xyz, size xyz)"""
    with world.modify_world():
        for name, center, size in boxes:
            body = Body(name=PrefixedName(name), collision=ShapeCollection(shapes=[Box(scale=Scale(*size))]))
            world.add_connection(FixedConnection(
                parent=world.root, child=body,
                parent_T_connection_expression=T.from_xyz_rpy(*center, reference_frame=world.root)))

def pr2_world(boxes, mobile=False):
    from test.conftest import world_with_urdf_factory
    world = world_with_urdf_factory(PR2)
    add_boxes(world, boxes)
    if not mobile:
        with world.modify_world():
            world.move_branch_with_fixed_connection(
                world.get_body_by_name("base_footprint"), world.root)
        drive = world.get_body_by_name("base_footprint").parent_connection
        assert isinstance(drive, FixedConnection), drive
    JointState.from_str_dict(START, world=world).apply_to(world)
    return world
