"""A position that cannot be read does not turn a finished move or stop into an error.

The replies of apyrobo mcp carry the robot's position. When reading it failed, the
whole reply became an error, so an agent was told that a stop had failed when the
robot had stopped, and could send a move again that had already run.
"""

from __future__ import annotations

import json

import pytest

from apyrobo.mcp_server import build_server


def _raises():
    raise TimeoutError("no odometry yet")


@pytest.fixture
def server():
    server = build_server("mock://turtlebot4")
    server.toolbox.robot._adapter.get_position = _raises
    return server


def _call(server, tool, **arguments):
    """The tool's reply as a client reads it; strict JSON, so no NaN."""
    response = server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": tool, "arguments": arguments},
    })
    text = response["result"]["content"][0]["text"]
    assert response["result"]["isError"] is False, text

    def refuse(token):
        raise AssertionError(f"{token} is not JSON")

    return json.loads(text, parse_constant=refuse)


def _position_is_null(body, why="no odometry yet"):
    assert body["position"] is None
    assert why in body["position_note"]


def test_a_stop_that_worked_says_stopped(server, monkeypatch):
    stops = []
    adapter = server.toolbox.robot._adapter
    stop = adapter.stop
    monkeypatch.setattr(adapter, "stop", lambda: (stops.append(1), stop()))
    body = _call(server, "stop")
    assert stops
    assert body["status"] == "stopped"
    _position_is_null(body)


def test_a_move_that_ran_says_moved(server):
    body = _call(server, "move_to", x=1.0, y=1.0)
    assert server.toolbox.robot._adapter._position == (1.0, 1.0)
    assert body["status"] == "moved"
    _position_is_null(body)


def test_a_task_that_ran_says_completed(server):
    body = _call(server, "execute_task", task="go to (2, 2)")
    assert server.toolbox.robot._adapter._position == (2.0, 2.0)
    assert body["status"] == "completed"
    _position_is_null(body)


def test_robot_status_still_gives_the_health_and_the_policy(server):
    body = _call(server, "robot_status")
    _position_is_null(body)
    assert body["health"]["state"] == "connected"
    assert body["safety_policy"]


def test_a_plan_has_no_time_estimate(server):
    body = _call(server, "plan_task", task="go to (2, 2)")
    assert body["steps"]
    estimates = [v for v in body.values() if isinstance(v, dict) and "estimated_seconds" in v]
    (estimate,) = estimates
    assert estimate["estimated_seconds"] is None
    assert "no odometry yet" in estimate["note"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_position_that_is_not_finite_is_null(server, bad):
    server.toolbox.robot._adapter.get_position = lambda: (bad, 0.0)
    _position_is_null(_call(server, "robot_status"), why="the robot reported")


def test_a_heading_that_cannot_be_read_is_null(server):
    server.toolbox.robot._adapter.get_orientation = _raises
    assert _call(server, "rotate", angle_rad=0.5)["heading_rad"] is None
    assert _call(server, "robot_status")["heading_rad"] is None


def test_a_position_that_can_be_read_has_no_note():
    body = _call(build_server("mock://turtlebot4"), "robot_status")
    assert body["position"] == {"x": 0.0, "y": 0.0}
    assert "position_note" not in body


def test_a_zone_still_refuses_the_move_while_the_position_is_unknown():
    zone = {"x_min": 5.0, "x_max": 6.0, "y_min": 5.0, "y_max": 6.0}
    server = build_server("mock://turtlebot4", no_go_zones=[zone])
    server.toolbox.robot._adapter.get_position = _raises
    response = server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "move_to", "arguments": {"x": 1.0, "y": 1.0}},
    })
    assert response["result"]["isError"] is True
    assert "REFUSED" in response["result"]["content"][0]["text"]
    assert server.toolbox.robot._adapter._position == (0.0, 0.0)


def test_the_audit_log_does_not_call_the_move_or_the_stop_failed(tmp_path):
    log = tmp_path / "audit.jsonl"
    server = build_server("mock://turtlebot4", audit_log=log)
    server.toolbox.robot._adapter.get_position = _raises
    _call(server, "move_to", x=1.0, y=1.0)
    _call(server, "stop")
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert [(line["tool"], line["decision"]) for line in lines] == [
        ("move_to", "started"), ("move_to", "ran"), ("stop", "ran"),
    ]
