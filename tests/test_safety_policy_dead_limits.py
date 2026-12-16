"""SafetyPolicy refuses limits that would switch their own check off.

A floor, distance or tolerance of NaN never compares as exceeded, and a timer
given infinity or a string dies in its own thread, so the limit was set but
never acted. Values that mean "off" on purpose still work.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any

import pytest

from apyrobo import Robot, SafetyEnforcer, SafetyPolicy
from apyrobo.config import ApyroboConfig
from apyrobo.safety.enforcer import SafetyViolation

NOT_NUMBERS = [math.nan, "2", True]
TIMERS = ["move_timeout", "watchdog_interval", "escalation_timeout"]


@pytest.mark.parametrize("field", TIMERS)
@pytest.mark.parametrize("bad", [*NOT_NUMBERS, math.inf, 1e12, 0, -1], ids=repr)
def test_a_time_no_timer_can_wait_is_refused(field: str, bad: Any) -> None:
    with pytest.raises(ValueError, match=f"{field} must be a number of seconds"):
        SafetyPolicy(**{field: bad})


def test_the_watchdog_interval_cannot_be_none() -> None:
    with pytest.raises(ValueError, match="watchdog_interval must be a number of seconds"):
        SafetyPolicy(watchdog_interval=None)  # type: ignore[arg-type]


@pytest.mark.parametrize("field", ["human_proximity_limit", "watchdog_tolerance"])
@pytest.mark.parametrize("bad", [*NOT_NUMBERS, None, -0.1], ids=repr)
def test_a_distance_that_never_trips_is_refused(field: str, bad: Any) -> None:
    with pytest.raises(ValueError, match=f"{field} must be a number of 0 or more"):
        SafetyPolicy(**{field: bad})


@pytest.mark.parametrize("bad", [*NOT_NUMBERS, None, -1, 101, math.inf], ids=repr)
def test_a_battery_floor_outside_0_to_100_is_refused(bad: Any) -> None:
    with pytest.raises(ValueError, match="min_battery_pct must be a number from 0 to 100"):
        SafetyPolicy(min_battery_pct=bad)


def test_values_that_mean_off_still_work() -> None:
    policy = SafetyPolicy(
        min_battery_pct=0, human_proximity_limit=0, watchdog_tolerance=math.inf,
        move_timeout=None, escalation_timeout=None,
    )
    enforcer = SafetyEnforcer(Robot.discover("mock://dead_limits_off"), policy=policy)
    enforcer.move(1.0, 1.0, speed=0.5)
    assert enforcer.robot.get_position() == (1.0, 1.0)
    enforcer.stop()


def test_an_escalation_without_timeout_waits_for_the_human(
    caplog: pytest.LogCaptureFixture,
) -> None:
    enforcer = SafetyEnforcer(
        Robot.discover("mock://dead_limits_esc"),
        policy=SafetyPolicy(escalation_timeout=None),
    )
    answers: list[bool] = []
    waiting = threading.Thread(
        target=lambda: answers.append(enforcer.escalate("blocked")), daemon=True)
    waiting.start()
    deadline = time.monotonic() + 10
    while "waiting for programmatic ACK" not in caplog.text and time.monotonic() < deadline:
        time.sleep(0.01)
    enforcer.acknowledge_escalation()
    waiting.join(10)
    assert answers == [True]
    assert "waiting for programmatic ACK (no timeout)" in caplog.text


def test_a_config_file_with_a_dead_limit_is_refused(tmp_path: Any) -> None:
    path = tmp_path / "apyrobo.yaml"
    path.write_text("safety:\n  human_proximity_limit: .nan\n")
    with pytest.raises(ValueError, match="human_proximity_limit must be"):
        ApyroboConfig.from_file(path).safety_policy()


def test_start_watchdog_refuses_an_interval_it_cannot_wait() -> None:
    enforcer = SafetyEnforcer(
        Robot.discover("mock://dead_limits_wd"), policy=SafetyPolicy(name="wd"))
    with pytest.raises(ValueError, match="interval must be a number of seconds"):
        enforcer.start_watchdog(interval=math.nan)
    assert enforcer.policy.watchdog_interval == 2.0


@pytest.mark.parametrize(("x", "y", "name"), [(None, 1.0, "x"), (1.0, None, "y")])
def test_a_move_without_a_coordinate_is_refused(x: Any, y: Any, name: str) -> None:
    robot = Robot.discover("mock://dead_limits_move")
    start = robot.get_position()
    enforcer = SafetyEnforcer(robot)
    with pytest.raises(SafetyViolation, match=f"{name} must be a finite number, got None"):
        enforcer.move(x, y, speed=0.5)
    assert robot.get_position() == start
    assert enforcer.moves_sent == 0


def test_a_turn_without_an_angle_is_refused() -> None:
    enforcer = SafetyEnforcer(Robot.discover("mock://dead_limits_turn"))
    with pytest.raises(SafetyViolation, match="angle_rad must be a finite number, got None"):
        enforcer.rotate(None)  # type: ignore[arg-type]
