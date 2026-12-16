"""The telemetry block holds what a real Robot reports.

Robot has no get_battery_level() or get_active_errors(): both come from the
adapter's health report. The older tests use a MagicMock, which has every method,
so they could not see that a Robot's battery never reached the planner.
"""

from __future__ import annotations

import pytest

from apyrobo.core.robot import Robot
from apyrobo.skills.telemetry_context import TelemetryContextProvider


@pytest.fixture
def robot():
    return Robot.discover("mock://a")


def block(robot) -> str:
    """One sample, formatted, without waiting for the background thread."""
    provider = TelemetryContextProvider(robot, refresh_interval=60.0)
    try:
        return provider._sample().to_context_string()
    finally:
        provider.stop()


def test_a_robot_gives_position_and_battery(robot):
    lines = block(robot).splitlines()
    assert lines[1:] == ["Position: x=0.00, y=0.00", "Battery:  100%"]


@pytest.mark.parametrize(
    ("health", "line"),
    [
        ({"battery_pct": 41.6}, "Battery:  42%"),
        ({"battery_pct": 0.8}, "Battery:  1%"),  # percent, not a fraction
        ({"battery_pct": 0}, "Battery:  0%"),
        ({"battery_pct": None}, None),
        ({"battery_pct": float("nan")}, None),
        ({"battery_pct": "low"}, None),
        ({}, None),
        (None, None),
    ],
)
def test_battery_values(robot, monkeypatch, health, line):
    monkeypatch.setattr(robot._adapter, "get_health", lambda: health)
    text = block(robot)
    assert "Position: x=0.00, y=0.00" in text
    assert [x for x in text.splitlines() if "Battery" in x] == ([line] if line else [])


@pytest.mark.parametrize(
    ("count", "line"),
    [(2, "Errors:   2 reported by the robot"), (0, None), (None, None)],
)
def test_error_count(robot, monkeypatch, count, line):
    monkeypatch.setattr(robot._adapter, "get_health", lambda: {"errors": count})
    assert [x for x in block(robot).splitlines() if "Errors" in x] == ([line] if line else [])


def test_a_failed_health_read_keeps_the_position(robot, monkeypatch):
    def fail():
        raise TimeoutError("no answer")

    monkeypatch.setattr(robot._adapter, "get_health", fail)
    assert block(robot).splitlines()[1:] == ["Position: x=0.00, y=0.00"]


def test_an_object_with_its_own_battery_method_is_asked_first():
    class Own:
        def get_battery_level(self):
            return 0.82

        def get_health(self):
            return {"battery_pct": 5.0}

    assert block(Own()).splitlines()[1:] == ["Battery:  82%"]
