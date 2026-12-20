"""After a stop, neither a retry nor a rollback moves the robot again.

The enforcer's own stops (move timeout, zone entered, position too old,
watchdog) used to be followed by the next attempt of a skill with retries, and
RollbackExecutor used to drive the robot back after any stop.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from apyrobo.core.robot import Robot
from apyrobo.core.schemas import TaskResult, TaskStatus
from apyrobo.safety.enforcer import SafetyEnforcer, SafetyPolicy
from apyrobo.skills import handlers
from apyrobo.skills.executor import SkillExecutor, SkillGraph
from apyrobo.skills.rollback import RollbackExecutor, RollbackRegistry
from apyrobo.skills.skill import BUILTIN_SKILLS, Skill, SkillStatus

ZONE = {"x_min": 0.5, "y_min": 1.0, "x_max": 1.5, "y_max": 2.0}


class _Robot:
    """Moves at once, or (blocking) halts at *halfway* until stop() ends the move."""

    def __init__(self) -> None:
        self._inner = Robot.discover("mock://no-move-after-a-safety-stop")
        self.sent: list[Any] = []
        self.position = (0.0, 0.0)
        self.halfway: tuple[float, float] | None = None
        self.age: float | None = None
        self._stopped = threading.Event()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def get_position(self) -> tuple[float, float]:
        return self.position

    def get_position_age(self) -> float | None:
        return self.age

    def move(self, x: float, y: float, speed: float | None = None) -> None:
        self.sent.append((x, y))
        if self.halfway is not None:
            self.position, self.halfway = self.halfway, None
            self._stopped.clear()
            assert self._stopped.wait(10), "nothing stopped the move"
            raise RuntimeError("goal canceled")
        self.position = (x, y)

    def stop(self) -> None:
        self.sent.append("stop")
        self._stopped.set()


def _timeout(robot: _Robot) -> SafetyPolicy:
    return SafetyPolicy(move_timeout=0.2)


def _zone(robot: _Robot) -> SafetyPolicy:
    robot.halfway = (1.0, 1.5)  # off the straight route, inside the zone
    return SafetyPolicy(
        collision_zones=[ZONE], check_zones_during_move=True, watchdog_interval=0.05
    )


def _stale(robot: _Robot) -> SafetyPolicy:
    robot.age = 60.0
    return SafetyPolicy(
        collision_zones=[ZONE], check_zones_during_move=True, watchdog_interval=0.05
    )


def _watchdog(robot: _Robot) -> SafetyPolicy:
    robot.halfway = (-5.0, 0.0)
    return SafetyPolicy(watchdog_tolerance=1.0, watchdog_interval=0.05)


@pytest.fixture
def add_handler() -> Iterator[Callable[[str, Callable[..., bool]], Skill]]:
    added: list[str] = []

    def add(name: str, handler: Callable[..., bool]) -> Skill:
        handlers._DEFAULT_REGISTRY.add(name, handler)
        added.append(name)
        return Skill(skill_id=name, name=name, retry_count=2)

    yield add
    for name in added:
        handlers._DEFAULT_REGISTRY.remove(name)


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
@pytest.mark.parametrize("policy", [_timeout, _zone, _stale, _watchdog])
def test_a_move_the_enforcer_stopped_is_not_sent_again(
    add_handler: Any, policy: Callable[[_Robot], SafetyPolicy],
) -> None:
    def drive(robot: Any, params: dict[str, Any]) -> bool:
        robot.move(x=2.0, y=0.0)
        return True

    robot = _Robot()
    robot.halfway = (1.0, 0.0)
    enforcer = SafetyEnforcer(robot, policy=policy(robot))
    executor = SkillExecutor(enforcer)

    assert executor.execute_skill(add_handler("drive_safely", drive)) == SkillStatus.FAILED
    assert robot.sent == [(2.0, 0.0), "stop"]
    assert executor.failure_reason("drive_safely") == (
        "a stop came in, so it was not tried again (goal canceled)"
    )
    enforcer.stop()


def test_check_watchdog_counts_as_a_stop(add_handler: Any) -> None:
    robot = _Robot()
    enforcer = SafetyEnforcer(robot, policy=SafetyPolicy(watchdog_tolerance=1.0))

    def drive_then_drift(r: Any, params: dict[str, Any]) -> bool:
        r.move(x=2.0, y=0.0)
        robot.position = (9.0, 0.0)
        enforcer.check_watchdog()
        return False

    skill = add_handler("drive_then_drift", drive_then_drift)
    assert SkillExecutor(enforcer).execute_skill(skill) == SkillStatus.FAILED
    assert robot.sent == [(2.0, 0.0), "stop"]


def _run_with_rollback(
    robot: _Robot, enforcer: SafetyEnforcer, last: Skill, *between: str,
) -> tuple[RollbackExecutor, TaskResult]:
    """navigate_to (3, 0), then *between*, then *last*."""
    graph = SkillGraph()
    graph.add_skill(BUILTIN_SKILLS["navigate_to"], parameters={"x": 3.0, "y": 0.0})
    previous = "navigate_to"
    for skill_id in between:
        graph.add_skill(BUILTIN_SKILLS[skill_id], depends_on=[previous])
        previous = skill_id
    graph.add_skill(last, depends_on=[previous])
    runner = RollbackExecutor(SkillExecutor(enforcer), RollbackRegistry(enforcer))
    result = runner.execute_graph(graph)
    assert result.status is TaskStatus.FAILED
    return runner, result


@pytest.mark.parametrize("how", ["stop", "_stop_robot"])
def test_a_rollback_leaves_a_stopped_robot_where_it_is(add_handler: Any, how: str) -> None:
    # _stop_robot: how the enforcer stops the robot by itself.
    robot = _Robot()
    enforcer = SafetyEnforcer(robot)

    def stopped(r: Any, params: dict[str, Any]) -> bool:
        getattr(enforcer, how)()
        raise RuntimeError("goal canceled")

    runner, result = _run_with_rollback(robot, enforcer, add_handler("stopped", stopped))

    assert robot.sent == [(3.0, 0.0), "stop"]
    assert runner.last_rollback == []
    assert result.metadata == {
        "rolled_back": False,
        "rolled_back_skills": [],
        "not_rolled_back_skills": ["navigate_to"],
    }
    assert "the robot was stopped" in (result.error or "")
    assert (result.error or "").endswith("not rolled back: navigate_to")


def _fails(robot: Any, params: dict[str, Any]) -> bool:
    return False


@pytest.mark.parametrize("between", [(), ("stop",)])
def test_a_failure_without_a_stop_is_still_rolled_back(
    add_handler: Any, between: tuple[str, ...],
) -> None:
    """Also when the plan itself has a stop step."""
    robot = _Robot()
    enforcer = SafetyEnforcer(robot)
    _, result = _run_with_rollback(robot, enforcer, add_handler("fails", _fails), *between)

    assert robot.sent == [(3.0, 0.0), *between, (0.0, 0.0)]
    assert result.metadata["rolled_back"] is True
    assert result.error == "Skill 'fails' failed"
    enforcer.stop()


def test_a_stop_during_the_rollback_ends_it(add_handler: Any) -> None:
    robot = _Robot()
    enforcer = SafetyEnforcer(robot)
    registry = RollbackRegistry(enforcer)
    registry.register("stop", lambda params: enforcer.stop)  # someone stops it here

    graph = SkillGraph()
    graph.add_skill(BUILTIN_SKILLS["navigate_to"], parameters={"x": 3.0, "y": 0.0})
    graph.add_skill(BUILTIN_SKILLS["stop"], depends_on=["navigate_to"])
    graph.add_skill(add_handler("fails", _fails), depends_on=["stop"])
    result = RollbackExecutor(SkillExecutor(enforcer), registry).execute_graph(graph)

    assert robot.sent == [(3.0, 0.0), "stop", "stop"]
    assert result.metadata["rolled_back_skills"] == ["stop"]
    assert result.metadata["not_rolled_back_skills"] == ["navigate_to"]
