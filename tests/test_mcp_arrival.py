"""move_to and execute_task carry the adapter's arrival check after a Nav2 success."""

from __future__ import annotations

from apyrobo.mcp_server import build_server

SHORT = {
    "goal": {"x": 2.0, "y": 0.0},
    "position": {"x": 1.6, "y": 0.0},
    "distance_m": 0.4,
    "tolerance_m": 0.25,
    "frame": "map",
    "note": "Nav2 reported the goal reached, but ... it may have stopped short.",
}


def _server(arrival):
    server = build_server()
    server.toolbox.robot._adapter.last_arrival = arrival
    return server


def test_move_to_reports_a_robot_short_of_the_goal():
    reply = _server(dict(SHORT)).toolbox.call("move_to", {"x": 2, "y": 0})
    assert reply["status"] == "moved"  # not turned into a failure
    assert reply["arrival"]["distance_m"] == 0.4
    assert reply["arrival"]["position"] == {"x": 1.6, "y": 0.0}
    assert "note" not in reply["arrival"]
    assert reply["arrival_note"] == SHORT["note"]


def test_execute_task_reports_the_last_drive():
    reply = _server(dict(SHORT)).toolbox.call("execute_task", {"task": "go to (2, 0)"})
    assert reply["status"] == "completed"
    assert reply["arrival_note"] == SHORT["note"]


def test_arrival_within_tolerance_has_no_note():
    within = {k: v for k, v in SHORT.items() if k != "note"}
    reply = _server(within).toolbox.call("move_to", {"x": 2, "y": 0})
    assert reply["arrival"]["distance_m"] == 0.4
    assert "arrival_note" not in reply


def test_no_arrival_field_without_an_adapter_check():
    reply = build_server().toolbox.call("move_to", {"x": 1, "y": 0})
    assert "arrival" not in reply and "arrival_note" not in reply


def test_no_arrival_field_when_nothing_drove():
    server = _server(dict(SHORT))
    reply = server.toolbox.call("robot_status", {})
    assert "arrival" not in reply
    assert server.toolbox.arrival_fields(server.toolbox.enforcer.moves_sent) == {}
