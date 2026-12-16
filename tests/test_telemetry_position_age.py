"""The telemetry block says so when the robot's position is old.

ros2:// keeps giving the last position when odometry stops, and the block's header
only says when the robot was asked.
"""

from __future__ import annotations

import time

import pytest

from apyrobo.core.robot import Robot
from apyrobo.skills.telemetry_context import TelemetryContextProvider, TelemetrySnapshot


def position_line(robot) -> str:
    """The Position line of one sample, without waiting for the background thread."""
    provider = TelemetryContextProvider(robot, refresh_interval=60.0)
    try:
        return provider._sample().to_context_string().splitlines()[1]
    finally:
        provider.stop()


@pytest.mark.parametrize(
    ("age", "note"),
    [
        (42.0, " (may be old, last reported 42s ago)"),
        (3.4, " (may be old, last reported 3s ago)"),
        (3.0, ""),
        (0.1, ""),
        (None, ""),
        (float("inf"), ""),
        (float("nan"), ""),
        ("old", ""),
    ],
)
def test_an_old_position_is_marked(monkeypatch, age, note):
    robot = Robot.discover("mock://a")
    monkeypatch.setattr(robot._adapter, "get_position_age", lambda: age, raising=False)
    assert position_line(robot) == "Position: x=0.00, y=0.00" + note


def test_an_adapter_that_cannot_tell_adds_nothing():
    assert position_line(Robot.discover("mock://a")) == "Position: x=0.00, y=0.00"


def test_a_failed_age_read_keeps_the_position(monkeypatch):
    def fail():
        raise TimeoutError("no answer")

    robot = Robot.discover("mock://a")
    monkeypatch.setattr(robot._adapter, "get_position_age", fail, raising=False)
    assert position_line(robot) == "Position: x=0.00, y=0.00"


def test_the_age_counts_the_time_since_the_sample():
    snapshot = TelemetrySnapshot(time.monotonic() - 10.0, position=(1.0, 2.0), position_age=20.0)
    assert snapshot.to_context_string().splitlines() == [
        "[Robot State — sampled 10.0s ago]",
        "Position: x=1.00, y=2.00 (may be old, last reported 30s ago)",
    ]


def test_a_position_that_was_fresh_when_read_is_not_marked():
    # The header already says how long ago the robot was asked.
    snapshot = TelemetrySnapshot(time.monotonic() - 10.0, position=(1.0, 2.0), position_age=0.1)
    assert snapshot.to_context_string().splitlines()[1] == "Position: x=1.00, y=2.00"
