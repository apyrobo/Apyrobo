"""Rollback does not drive to a place it made up, or claim an undo that failed.

Undoing navigate_to sends the robot back to where it was. When that position could
not be read, the undo used to send it to (0, 0), and an undo that raised was still
listed as rolled back.
"""

from __future__ import annotations

from typing import Any

import pytest

from apyrobo.core.robot import Robot
from apyrobo.core.schemas import TaskStatus
from apyrobo.observability import clear_event_handlers, on_event
from apyrobo.safety.enforcer import SafetyEnforcer, SafetyPolicy
from apyrobo.skills.executor import SkillExecutor, SkillGraph, SkillStatus
from apyrobo.skills.rollback import RollbackExecutor, RollbackRegistry
from apyrobo.skills.skill import BUILTIN_SKILLS

START = (5.0, 5.0)
GOAL = (6.0, 5.0)


@pytest.fixture(autouse=True)
def clear_obs_handlers():
    yield
    clear_event_handlers()


@pytest.fixture
def robot() -> Robot:
    robot = Robot.discover("mock://turtlebot4")
    robot.move(*START)
    return robot


class FailingPick(SkillExecutor):
    def execute_skill(self, skill, parameters: dict[str, Any] | None = None) -> SkillStatus:
        if skill.skill_id == "pick_object":
            return SkillStatus.FAILED
        return super().execute_skill(skill, parameters)


def run_until_the_pick_fails(robot: Any) -> tuple[RollbackExecutor, Any]:
    """Drive to GOAL, then fail the pick, so navigate_to has to be undone."""
    graph = SkillGraph()
    graph.add_skill(BUILTIN_SKILLS["navigate_to"], parameters={"x": GOAL[0], "y": GOAL[1]})
    graph.add_skill(BUILTIN_SKILLS["pick_object"], depends_on=["navigate_to"])
    rollback = RollbackExecutor(FailingPick(robot), RollbackRegistry(robot))
    return rollback, rollback.execute_graph(graph)


def no_answer():
    raise TimeoutError("no answer")


@pytest.mark.parametrize(
    "read",
    [
        no_answer,
        lambda: None,
        lambda: (),
        lambda: (float("nan"), 1.0),
        lambda: (1.0, float("inf")),
    ],
    ids=["raises", "none", "empty", "nan", "inf"],
)
def test_the_robot_stays_put_when_its_start_is_not_known(robot, monkeypatch, read) -> None:
    monkeypatch.setattr(robot._adapter, "get_position", read)
    rollback, result = run_until_the_pick_fails(robot)

    assert robot._adapter._position == GOAL  # not (0, 0)
    assert result.status == TaskStatus.FAILED
    assert result.metadata == {
        "rolled_back": False,
        "rolled_back_skills": [],
        "not_rolled_back_skills": ["navigate_to"],
    }
    assert rollback.last_rollback == []


def test_a_position_with_a_heading_is_used(robot, monkeypatch) -> None:
    adapter = robot._adapter
    monkeypatch.setattr(adapter, "get_position", lambda: (*adapter._position, 0.3))
    _, result = run_until_the_pick_fails(robot)

    assert adapter._position == START
    assert result.metadata["rolled_back"] is True


def test_isaac_sim_goes_back_to_where_it_was() -> None:
    """isaac_sim:// returns (x, y, theta)."""
    import apyrobo.core.isaac_adapter  # noqa: F401  (registers isaac_sim://)

    robot = Robot.discover("isaac_sim://test", offline=True)
    robot.move(*START)
    undo = RollbackRegistry(robot).get_undo("navigate_to", {})
    robot.move(*GOAL)
    undo()
    assert robot.get_position()[:2] == START


def test_an_undo_the_safety_policy_refuses_is_not_reported_as_done(robot) -> None:
    """The robot drove out of a no-go zone, so the way back is refused."""
    events: list[Any] = []
    on_event(events.append)
    zone = {"x_min": 4.5, "x_max": 5.5, "y_min": 4.5, "y_max": 5.5}
    enforcer = SafetyEnforcer(robot, policy=SafetyPolicy(collision_zones=[zone]))
    undo_first = RollbackRegistry(enforcer).get_undo("navigate_to", {})
    with pytest.raises(Exception, match="zone"):
        undo_first()

    graph = SkillGraph()
    graph.add_skill(BUILTIN_SKILLS["stop"])
    graph.add_skill(BUILTIN_SKILLS["pick_object"], depends_on=["stop"])
    registry = RollbackRegistry(enforcer)
    registry.register("stop", lambda params: undo_first)
    result = RollbackExecutor(FailingPick(enforcer), registry).execute_graph(graph)

    assert robot._adapter._position == START
    assert result.metadata["rolled_back"] is False
    assert result.metadata["not_rolled_back_skills"] == ["stop"]
    (event,) = [e for e in events if e.event_type == "plan.rolled_back"]
    assert event.data["rolled_back_skills"] == []
    assert event.data["not_rolled_back_skills"] == ["stop"]


def test_one_failed_undo_does_not_hide_the_others(robot) -> None:
    graph = SkillGraph()
    graph.add_skill(BUILTIN_SKILLS["navigate_to"], parameters={"x": GOAL[0], "y": GOAL[1]})
    graph.add_skill(BUILTIN_SKILLS["stop"], depends_on=["navigate_to"])
    graph.add_skill(BUILTIN_SKILLS["pick_object"], depends_on=["stop"])
    registry = RollbackRegistry(robot)
    registry.register("stop", lambda params: no_answer)
    result = RollbackExecutor(FailingPick(robot), registry).execute_graph(graph)

    assert robot.get_position() == START
    assert result.metadata == {
        "rolled_back": False,
        "rolled_back_skills": ["navigate_to"],
        "not_rolled_back_skills": ["stop"],
    }
