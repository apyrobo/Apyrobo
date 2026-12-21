"""Running a plan with no steps is a failure, not a completed task.

A planner returns an empty plan for a task it refuses. execute_graph() used to
report that plan as completed, 0 of 0 steps.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from apyrobo.core.robot import Robot
from apyrobo.core.schemas import TaskResult, TaskStatus
from apyrobo.skills.agent import Agent
from apyrobo.skills.executor import SkillExecutor, SkillGraph
from apyrobo.skills.failover import FailoverExecutor
from apyrobo.skills.rollback import RollbackExecutor, RollbackRegistry
from apyrobo.skills.skill import BUILTIN_SKILLS
from apyrobo.swarm.bus import SwarmBus
from apyrobo.swarm.coordinator import SwarmCoordinator

REFUSED = "go to the kitchen"  # no coordinates, so the rule planner refuses it


def _assert_nothing_ran(result: TaskResult) -> None:
    assert result.status is TaskStatus.FAILED
    assert (result.steps_completed, result.steps_total) == (0, 0)
    assert result.error is not None
    assert "no steps" in result.error and "refuses" in result.error


@pytest.mark.parametrize("parallel", [False, True])
def test_a_refused_task_run_by_hand_is_failed(parallel: bool) -> None:
    robot = Robot.discover("mock://turtlebot4")
    plan = Agent(provider="rule").plan(REFUSED, robot)
    assert len(plan) == 0

    _assert_nothing_ran(SkillExecutor(robot).execute_graph(plan, parallel=parallel))


def test_the_state_store_records_the_failure() -> None:
    store = MagicMock()
    executor = SkillExecutor(Robot.discover("mock://turtlebot4"), state_store=store)

    _assert_nothing_ran(executor.execute_graph(SkillGraph(), trace_id="t1"))

    store.complete_task.assert_not_called()
    store.fail_task.assert_called_once()
    assert "no steps" in store.fail_task.call_args.kwargs["error"]


def test_a_swarm_of_one_does_not_complete_a_refused_task() -> None:
    bus = SwarmBus()
    bus.register(Robot.discover("mock://turtlebot4"))

    result = SwarmCoordinator(bus).execute_task(REFUSED, Agent(provider="rule"))

    assert result.status is TaskStatus.FAILED


@pytest.mark.parametrize("robots", [1, 2, 3])
def test_a_swarm_gives_the_planners_reason_for_a_refused_task(robots: int) -> None:
    bus = SwarmBus()
    for i in range(robots):
        bus.register(Robot.discover(f"mock://tb{i}"))
    coordinator = SwarmCoordinator(bus)
    agent = Agent(provider="rule")

    result = coordinator.execute_task(REFUSED, agent)

    assert result.status is TaskStatus.FAILED
    assert (result.steps_completed, result.steps_total) == (0, 0)
    assert agent.last_refusal
    assert result.error == agent.last_refusal
    assert coordinator.events == []
    assert all(a.status is TaskStatus.FAILED for a in coordinator.assignments)


def test_a_swarm_still_completes_a_task_it_can_plan() -> None:
    bus = SwarmBus()
    bus.register(Robot.discover("mock://tb0"))
    bus.register(Robot.discover("mock://tb1"))

    result = SwarmCoordinator(bus).execute_task("go to (1, 2)", Agent(provider="rule"))

    assert result.status is TaskStatus.COMPLETED
    assert result.steps_completed == result.steps_total > 0


def test_a_swarm_without_a_reason_says_the_plan_has_no_steps() -> None:
    bus = SwarmBus()
    bus.register(Robot.discover("mock://tb0"))
    bus.register(Robot.discover("mock://tb1"))
    agent = MagicMock(last_refusal=None)
    agent.plan.return_value = SkillGraph()

    _assert_nothing_ran(SwarmCoordinator(bus).execute_task("anything", agent))


def test_rollback_fails_a_plan_with_no_steps() -> None:
    robot = Robot.discover("mock://turtlebot4")
    executor = RollbackExecutor(SkillExecutor(robot), RollbackRegistry(robot))

    result = executor.execute_graph(SkillGraph())

    _assert_nothing_ran(result)
    assert result.metadata == {"rolled_back": False}


def test_failover_fails_a_plan_with_no_steps_without_a_safe_state_action() -> None:
    robot = MagicMock()
    failover = FailoverExecutor(SkillExecutor(robot))

    _assert_nothing_ran(failover.execute_graph(SkillGraph()))

    assert failover.last_safe_state_action is None
    robot.stop.assert_not_called()


@pytest.mark.parametrize("parallel", [False, True])
def test_a_plan_with_a_step_still_completes(parallel: bool) -> None:
    graph = SkillGraph()
    graph.add_skill(BUILTIN_SKILLS["stop"])

    executor = SkillExecutor(Robot.discover("mock://turtlebot4"))
    result = executor.execute_graph(graph, parallel=parallel)

    assert result.status is TaskStatus.COMPLETED
    assert (result.steps_completed, result.steps_total) == (1, 1)
