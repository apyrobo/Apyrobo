"""A skill with retries does not move the robot again after a stop.

The executor retries on any error. A move that failed because someone stopped
the robot was therefore sent again on the next attempt, and the skill reported
completed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest

from apyrobo.core.robot import Robot
from apyrobo.core.schemas import TaskStatus
from apyrobo.safety.enforcer import SafetyEnforcer, SafetyPolicy
from apyrobo.skills import handlers
from apyrobo.skills.executor import SkillExecutor, SkillGraph
from apyrobo.skills.skill import Skill, SkillStatus

ZONE = {"x_min": 50, "y_min": 50, "x_max": 51, "y_max": 51}


class _Robot:
    """Wraps mock://, records the commands, and runs a hook in a read or a move."""

    def __init__(self) -> None:
        self._inner = Robot.discover("mock://no-retry-after-stop")
        self.sent: list[str] = []
        self.on_read: Callable[[], Any] | None = None
        self.on_move: Callable[[], Any] | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _once(self, hook: str) -> None:
        call = getattr(self, hook)
        setattr(self, hook, None)
        if call:
            call()

    def get_position(self) -> tuple[float, float]:
        self._once("on_read")
        return self._inner.get_position()

    def move(self, **kwargs: Any) -> None:
        self.sent.append("move")
        self._once("on_move")
        self._inner.move(**kwargs)

    def stop(self) -> None:
        self.sent.append("stop")
        self._inner.stop()

    def cancel(self) -> None:
        self.sent.append("cancel")
        self._inner.cancel()


@pytest.fixture
def skill() -> Iterator[Skill]:
    """A skill with two retries that drives to (2, 0)."""

    def drive(robot: Any, params: dict[str, Any]) -> bool:
        robot.move(x=2.0, y=0.0)
        return True

    handlers._DEFAULT_REGISTRY.add("drive_with_retries", drive)
    yield Skill(skill_id="drive_with_retries", name="drive", retry_count=2)
    handlers._DEFAULT_REGISTRY.remove("drive_with_retries")


def _setup() -> tuple[_Robot, SafetyEnforcer, SkillExecutor]:
    robot = _Robot()
    # With a zone set, the enforcer reads the position before every move.
    enforcer = SafetyEnforcer(robot, policy=SafetyPolicy(collision_zones=[ZONE]))
    return robot, enforcer, SkillExecutor(enforcer)


@pytest.mark.parametrize("how", ["stop", "cancel"])
def test_a_move_refused_because_of_a_stop_is_not_sent_again(skill: Skill, how: str) -> None:
    robot, enforcer, executor = _setup()
    robot.on_read = getattr(enforcer, how)
    assert executor.execute_skill(skill) == SkillStatus.FAILED
    assert robot.sent == [how]
    reason = executor.failure_reason(skill.skill_id)
    assert reason.startswith("a stop came in, so it was not tried again")
    assert "was not sent" in reason  # the enforcer's own words are kept


@pytest.mark.parametrize("how", ["stop", "cancel"])
def test_a_move_that_fails_after_a_stop_is_not_sent_again(skill: Skill, how: str) -> None:
    robot, enforcer, executor = _setup()

    def stopped_mid_move() -> None:
        getattr(enforcer, how)()
        raise RuntimeError("goal canceled")

    robot.on_move = stopped_mid_move
    graph = SkillGraph()
    graph.add_skill(skill)
    result = executor.execute_graph(graph)
    assert result.status == TaskStatus.FAILED
    assert robot.sent == ["move", how]
    assert "a stop came in, so it was not tried again (goal canceled)" in (result.error or "")
    assert executor.events[-1].message.startswith("Failed after 1 attempts: a stop came in")


def test_a_failure_without_a_stop_is_still_retried(skill: Skill) -> None:
    robot, enforcer, executor = _setup()

    def fail() -> None:
        raise RuntimeError("no path")

    robot.on_move = fail
    assert executor.execute_skill(skill) == SkillStatus.COMPLETED
    assert robot.sent == ["move", "move"]
    enforcer.stop()


def test_the_skill_runs_again_when_asked_after_the_stop(skill: Skill) -> None:
    robot, enforcer, executor = _setup()
    robot.on_read = enforcer.stop
    assert executor.execute_skill(skill) == SkillStatus.FAILED
    assert executor.execute_skill(skill) == SkillStatus.COMPLETED
    assert robot.sent == ["stop", "move"]
    enforcer.stop()


def test_a_stop_before_the_first_attempt_keeps_the_skill_from_starting(
    skill: Skill, monkeypatch: pytest.MonkeyPatch,
) -> None:
    robot, enforcer, executor = _setup()

    def stop_while_checking(*_: Any) -> tuple[bool, str]:
        enforcer.stop()
        return True, ""

    monkeypatch.setattr(executor, "check_preconditions", stop_while_checking)
    assert executor.execute_skill(skill) == SkillStatus.FAILED
    assert robot.sent == ["stop"]
    assert executor.failure_reason(skill.skill_id) == "a stop came in before it started"
