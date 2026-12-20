"""A stop the robot has not confirmed is not reported as stopped."""
from __future__ import annotations

import json

import pytest

from apyrobo import mcp_server
from apyrobo.dashboard import _AUDIT_OK
from apyrobo.mcp_server import STOP_NOT_CONFIRMED, build_server
from tests.test_mcp_client_loss import SlowRobot, move
from tests.test_mcp_stop_during_move import Client, stop, text_of
from tests.test_vda5050_broker_away import agv  # noqa: F401  (a fixture)


@pytest.fixture
def log(tmp_path):
    return tmp_path / "audit.jsonl"


@pytest.fixture
def server(log, monkeypatch):
    monkeypatch.setattr(mcp_server, "STOP_CONFIRM_S", 0.1)
    return build_server(robot_uri="mock://stop-not-confirmed", audit_log=log)


def health(server, read):
    """Make the robot answer get_health() with what *read* returns."""
    server.toolbox.enforcer._robot.get_health = read


def call_stop(server):
    result = server.handle(stop())["result"]
    assert result["isError"] is False
    return json.loads(result["content"][0]["text"])


def last_line(log):
    return json.loads(log.read_text().splitlines()[-1])


def test_a_pending_stop_is_not_called_stopped(server, log):
    health(server, lambda: {"stop_pending": True})
    reply = call_stop(server)
    assert reply["status"] == "stop_not_confirmed"
    assert reply["stop_note"] == STOP_NOT_CONFIRMED
    assert "may still be moving" in reply["stop_note"] and "e-stop" in reply["stop_note"]
    assert reply["position"] == {"x": 0.0, "y": 0.0}
    line = last_line(log)
    assert (line["tool"], line["decision"]) == ("stop", "not_confirmed")
    assert line["detail"] == STOP_NOT_CONFIRMED
    assert line["stop_received"]
    assert "not_confirmed" not in _AUDIT_OK  # the dashboard shows it as a warning


def test_a_stop_confirmed_a_moment_later_is_stopped(server, log):
    answers = iter([True, True])
    health(server, lambda: {"stop_pending": next(answers, False)})
    assert call_stop(server)["status"] == "stopped"
    assert last_line(log)["decision"] == "ran"


def unreadable():
    raise OSError("no connection")


@pytest.mark.parametrize("read", [
    lambda: {"stop_pending": False},
    lambda: {"state": "connected"},  # an adapter without the field
    lambda: None,
    unreadable,
])
def test_every_other_health_answer_is_stopped_as_before(server, log, read):
    health(server, read)
    reply = call_stop(server)
    assert reply == {"status": "stopped", "position": {"x": 0.0, "y": 0.0}}
    line = last_line(log)
    assert line["decision"] == "ran" and "detail" not in line


@pytest.mark.parametrize("pending", [True, False])
def test_the_stopped_move_says_it_too(server, log, pending):
    slow = SlowRobot(server)
    health(server, lambda: {"stop_pending": pending})
    client = Client(server)
    try:
        client.send(move(2))
        assert slow.moving.wait(5)
        client.send(stop(3))
        text = text_of(client.reply(2))
        assert text.startswith("STOPPED:")
        assert (STOP_NOT_CONFIRMED in text) is pending
        status = json.loads(text_of(client.reply(3)))["status"]
        assert status == ("stop_not_confirmed" if pending else "stopped")
    finally:
        client.close()


def test_a_timed_out_move_says_it_too(log, monkeypatch):
    monkeypatch.setattr(mcp_server, "STOP_CONFIRM_S", 0.1)
    server = build_server(
        robot_uri="mock://stop-not-confirmed-timer", audit_log=log, max_move_seconds=0.2
    )
    SlowRobot(server)
    health(server, lambda: {"stop_pending": True})
    reply = server.handle(move(2))
    assert STOP_NOT_CONFIRMED in text_of(reply)
    line = last_line(log)
    assert line["decision"] == "timed_out" and STOP_NOT_CONFIRMED in line["detail"]


def test_vda5050_without_its_broker(server, log, agv):  # noqa: F811
    """The adapter's own answer: the cancelOrder goes out once the broker is back."""
    adapter, client = agv
    robot = server.toolbox.enforcer._robot
    robot.stop, robot.get_health = adapter.stop, adapter.get_health
    client.lose_broker()
    assert call_stop(server)["status"] == "stop_not_confirmed"
    client.broker_back()
    client.state()
    assert call_stop(server)["status"] == "stopped"
