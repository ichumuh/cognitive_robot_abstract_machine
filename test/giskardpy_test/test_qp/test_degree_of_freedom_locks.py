"""
Tests of locking degrees of freedom in the velocity bounds of the QP.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest

from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from cramph.monitors import CountTicks
from cramph.nodes_for_testing import ConstTrueNode
from cramph.statechart import Statechart
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPosition
from giskardpy.motion_statechart.tasks.joint_tasks import (
    ConnectionLock,
    JointPositionList,
    JointState,
)
from giskardpy.qp.dof_limits import DegreeOfFreedomLimitProfiler
from giskardpy.qp.qp_controller_config import QPControllerConfig
from krrood_spatial_math.spatial_types import Point3
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain

STANDSTILL_TOLERANCE = 1e-5
"""
Speed below which a locked degree of freedom counts as standing still, for the solver's
tolerance on its bounds.
"""

JERK_LIMIT_TOLERANCE = 1e-3
"""
Relative tolerance on the jerk limit, for the solver's tolerance on its bounds.
"""

# %% one joint


def _executor_with_joint_goal(
    *, world: World, config: QPControllerConfig, goal: float, ticks_until_locked: int
) -> StatechartExecutor:
    """
    :return: A compiled executor that moves the only joint of `world` to `goal` and locks
        it after `ticks_until_locked` ticks.
    """
    [connection] = world.controlled_connections
    executor = StatechartExecutor(
        context=StatechartContext(world=world),
        extensions=[MotionControl(qp_controller_config=config)],
    )
    statechart = Statechart(context=executor.context)
    counter = CountTicks(ticks=ticks_until_locked)
    lock = ConnectionLock(connections=[connection])
    joint_goal = JointPositionList(
        goal_state=JointState.from_mapping({connection: goal})
    )
    statechart.add_nodes(nodes=[counter, lock, joint_goal])
    lock.start_condition = counter.observes_true
    executor.compile(statechart=statechart)
    return executor


@pytest.mark.parametrize("ticks_until_locked", range(1, 40, 3))
@pytest.mark.parametrize(
    "config",
    [
        pytest.param(QPControllerConfig(target_frequency=20), id="20Hz"),
        pytest.param(
            QPControllerConfig(
                target_frequency=50, braking_time=timedelta(seconds=0.3)
            ),
            id="50Hz",
        ),
    ],
)
def test_locking_a_moving_joint_stops_it_within_its_jerk_limit(
    prismatic_bot, config, ticks_until_locked
):
    """
    Whenever a joint is locked, it brakes to rest within the prediction horizon without
    exceeding its jerk limit, and then stands still although its goal is elsewhere.
    """
    [connection] = prismatic_bot.controlled_connections
    connection.position = -0.9
    jerk_limit = (
        DegreeOfFreedomLimitProfiler(qp_controller_config=config)
        .resolve_limits(degree_of_freedom=connection.dof)
        .upper.jerk
    )
    executor = _executor_with_joint_goal(
        world=prismatic_bot,
        config=config,
        goal=0.9,
        ticks_until_locked=ticks_until_locked,
    )
    for _ in range(ticks_until_locked + 2):
        executor.tick()

    jerks, velocities = [], []
    for _ in range(config.prediction_horizon + 20):
        executor.tick()
        jerks.append(prismatic_bot.state[connection.dof.id].jerk)
        velocities.append(prismatic_bot.state[connection.dof.id].velocity)

    assert np.abs(jerks).max() <= jerk_limit * (1 + JERK_LIMIT_TOLERANCE)
    assert np.allclose(
        velocities[config.prediction_horizon :], 0, atol=STANDSTILL_TOLERANCE
    )


# %% the drive of a robot


@pytest.fixture()
def pr2_hand_goal(pr2_world_state_reset):
    """
    The PR2, the chain from the world root to its right hand, and a goal within its
    reach.
    """
    world = pr2_world_state_reset
    tip = world.get_kinematic_structure_entity_by_name("r_gripper_tool_frame")
    chain = KinematicChain(root=world.root, tip=tip)
    root_P_tip = world.transform(tip.global_pose, world.root).to_np()[:3, 3]
    goal = Point3(*(root_P_tip + [-0.1, 0.1, 0.1]), reference_frame=world.root)
    return world, chain, goal


@pytest.mark.parametrize("is_locked", [True, False])
def test_locked_drive_leaves_the_goal_to_the_arm(pr2_hand_goal, is_locked):
    """
    A hand goal on a chain with the drive in it is reached without driving while the
    drive is locked, and with driving otherwise.
    """
    world, chain, goal = pr2_hand_goal
    drive = world.get_body_by_name("base_footprint").parent_connection
    root_T_base = drive.child.global_pose.to_np()
    executor = StatechartExecutor(
        context=StatechartContext(world=world), extensions=[MotionControl()]
    )
    statechart = Statechart(context=executor.context)
    task = CartesianPosition(kinematic_chain=chain, goal_point=goal)
    lock = ConnectionLock(connections=[drive])
    unlocked = ConstTrueNode()
    statechart.add_nodes(nodes=[task, lock, unlocked])
    if not is_locked:
        lock.interrupt_condition = unlocked.observes_true

    executor.compile(statechart=statechart)
    for _ in range(200):
        executor.tick()

    assert np.allclose(
        world.transform(chain.tip.global_pose, world.root).to_np()[:3, 3],
        goal.to_np()[:3],
        atol=0.01,
    )
    base_stood_still = np.allclose(
        drive.child.global_pose.to_np(), root_T_base, atol=1e-4
    )
    assert base_stood_still == is_locked
