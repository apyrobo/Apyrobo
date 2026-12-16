"""The live dashboard does not claim more than it knows.

`apyrobo dashboard` runs in its own process and nothing reports skills or safety
events to it, so an empty list must not read as "all is well". The battery comes
from the adapter's health report, the only place a Robot gives one.
"""

from __future__ import annotations

import pytest

from apyrobo.core.robot import Robot
from apyrobo.dashboard import (
    RobotDashboard,
    _render_history_partial,
    _render_safety_partial,
    _render_status_partial,
)


@pytest.fixture
def robot():
    return Robot.discover("mock://turtlebot4")


def test_no_safety_events_is_not_shown_as_all_clear():
    html = _render_safety_partial([])
    assert "No safety events reported to this page" in html
    assert "does not see moves made or refused by apyrobo mcp" in html
    assert "--audit-log" in html
    assert "✅" not in html


def test_empty_history_says_what_the_page_cannot_see():
    html = _render_history_partial([])
    assert "No skills reported to this page" in html
    assert "does not see moves made or refused by apyrobo mcp" in html


def test_a_recorded_event_replaces_the_note(robot):
    dash = RobotDashboard(robot)
    dash.record_safety_event("collision_zone", "move to (3, 3)")
    dash.record_skill("navigate_to", "ok", 12.0)
    for html in (
        _render_safety_partial(dash.get_safety_events()),
        _render_history_partial(dash.get_skill_history()),
    ):
        assert "<table>" in html
        assert "reported to this page" not in html


def test_battery_comes_from_the_health_report(robot):
    status = RobotDashboard(robot).get_robot_status()
    assert status["battery_pct"] == 100
    assert "<span>100%</span>" in _render_status_partial(status)


@pytest.mark.parametrize(
    ("health", "shown"),
    [
        ({"battery_pct": 41.6}, 42),
        ({"battery_pct": 0.8}, 1),  # percent, not a fraction
        ({"battery_pct": 0}, 0),
        ({"battery_pct": None}, None),
        ({"battery_pct": float("nan")}, None),
        ({"battery_pct": "low"}, None),
        ({}, None),
    ],
)
def test_battery_values(robot, monkeypatch, health, shown):
    monkeypatch.setattr(robot._adapter, "get_health", lambda: health)
    status = RobotDashboard(robot).get_robot_status()
    assert status["connected"] is True
    assert status["battery_pct"] == shown


def test_a_failed_health_read_leaves_the_rest_of_the_status(robot, monkeypatch):
    def fail():
        raise TimeoutError("no answer")

    monkeypatch.setattr(robot._adapter, "get_health", fail)
    status = RobotDashboard(robot).get_robot_status()
    assert status["connected"] is True
    assert status["battery_pct"] is None
    assert status["position"] == {"x": 0.0, "y": 0.0}
    assert "<span>Battery</span><span>—</span>" in _render_status_partial(status)
