"""rotate has no default angle.

A rotate without angle_rad (for example ``{"angle": 1.57}``, a common
misspelling) used to turn 0 rad and report success, so
``apyrobo test-skill rotate`` said it passed. It is now refused before the
robot turns, on dispatch, SkillExecutor.execute_skill and a SkillGraph step.
An explicit 0 still works.
"""
from __future__ import annotations

import math
from unittest.mock import MagicMock

import pytest

from apyrobo.core.robot import Robot
from apyrobo.core.schemas import TaskStatus
from apyrobo.skills.executor import SkillExecutor, SkillGraph
from apyrobo.skills.handlers import dispatch
from apyrobo.skills.skill import BUILTIN_SKILLS, SkillStatus


def test_declared_parameters_have_no_angle_default() -> None:
    params = BUILTIN_SKILLS["rotate"].parameters
    assert "angle_rad" not in params


@pytest.mark.parametrize(
    ("params", "hint"),
    [({}, ""), ({"angle": 1.57}, " (got angle)"), ({"angle_rad": None, "speed": 0.5}, "")],
)
def test_dispatch_refuses_missing_angle(params: dict, hint: str) -> None:
    robot = MagicMock()
    with pytest.raises(ValueError) as err:
        dispatch("rotate", robot, params)
    assert f"'angle_rad' is missing{hint};" in str(err.value)
    assert "the robot did not move" in str(err.value)
    robot.rotate.assert_not_called()


@pytest.mark.parametrize("bad", ["left", [1], True, math.nan, math.inf])
def test_dispatch_refuses_non_numeric_angle(bad: object) -> None:
    robot = MagicMock()
    with pytest.raises(ValueError, match="'angle_rad' must be a finite number"):
        dispatch("rotate", robot, {"angle_rad": bad})
    robot.rotate.assert_not_called()


def test_dispatch_accepts_numeric_string_and_explicit_zero() -> None:
    robot = MagicMock()
    assert dispatch("rotate", robot, {"angle_rad": "1.5"}) is True
    robot.rotate.assert_called_with(angle_rad=1.5, speed=None)
    assert dispatch("rotate", robot, {"angle_rad": 0}) is True
    robot.rotate.assert_called_with(angle_rad=0.0, speed=None)


def test_execute_skill_without_angle_fails() -> None:
    executor = SkillExecutor(Robot.discover("mock://turtlebot4"))
    status = executor.execute_skill(BUILTIN_SKILLS["rotate"], {"angle": 1.57})
    assert status == SkillStatus.FAILED
    assert executor.state.get("last_rotation") is None


def test_execute_skill_with_angle_completes() -> None:
    executor = SkillExecutor(Robot.discover("mock://turtlebot4"))
    status = executor.execute_skill(BUILTIN_SKILLS["rotate"], {"angle_rad": 1.57})
    assert status == SkillStatus.COMPLETED


def test_graph_step_without_angle_fails_with_reason() -> None:
    graph = SkillGraph()
    graph.add_skill(BUILTIN_SKILLS["rotate"])
    result = SkillExecutor(Robot.discover("mock://turtlebot4")).execute_graph(graph)
    assert result.status == TaskStatus.FAILED
    assert result.error is not None and "'angle_rad' is missing" in result.error
