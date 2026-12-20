"""escalate() asks for help even when the stop itself fails."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from apyrobo.core.robot import Robot
from apyrobo.operations import WebhookEmitter
from apyrobo.safety.enforcer import SafetyEnforcer, SafetyPolicy


def _failing_stop() -> None:
    raise RuntimeError("no link to the base")


def _enforcer(
    monkeypatch: pytest.MonkeyPatch, emitter: Any, stop: Any = _failing_stop,
) -> SafetyEnforcer:
    robot = Robot.discover("mock://tb4")
    monkeypatch.setattr(robot, "stop", stop)
    # A wait for a person would take this long; the tests check it is skipped.
    policy = SafetyPolicy(name="esc", escalation_timeout=30.0)
    return SafetyEnforcer(robot, policy=policy, webhook_emitter=emitter)


def _recorder() -> tuple[WebhookEmitter, list[dict[str, Any]]]:
    events: list[dict[str, Any]] = []
    emitter = WebhookEmitter()
    emitter.add_callback("test", events.append)
    return emitter, events


def test_the_webhook_goes_out_and_the_stop_error_is_raised_at_once(monkeypatch, caplog):
    emitter, events = _recorder()
    enforcer = _enforcer(monkeypatch, emitter)

    start = time.monotonic()
    with pytest.raises(RuntimeError, match="no link to the base"):
        enforcer.escalate("door is blocked", {"door": 3})
    assert time.monotonic() - start < 5

    assert [e["event_type"] for e in events] == ["safety_escalation"]
    data = events[0]["data"]
    assert data["stop_error"] == "no link to the base"
    assert data["may_still_be_moving"] is True
    assert (data["reason"], data["context"]) == ("door is blocked", {"door": 3})
    assert "may still be moving" in caplog.text
    assert [e.event_type for e in enforcer.audit_log] == ["escalation"]
    assert enforcer.audit_log[0].details["may_still_be_moving"] is True
    assert enforcer.is_escalation_pending is False


def test_an_error_without_a_message_is_still_named(monkeypatch):
    def stop() -> None:
        raise TimeoutError

    emitter, events = _recorder()
    with pytest.raises(TimeoutError):
        _enforcer(monkeypatch, emitter, stop).escalate("door is blocked")
    assert events[0]["data"]["stop_error"] == "TimeoutError"


def test_a_broken_webhook_does_not_hide_the_stop_error(monkeypatch):
    class Broken:
        def emit(self, *args: Any, **kwargs: Any) -> None:
            raise ValueError("bad webhook")

    with pytest.raises(RuntimeError, match="no link to the base"):
        _enforcer(monkeypatch, Broken()).escalate("door is blocked")


def test_without_a_webhook_the_stop_error_is_raised(monkeypatch):
    with pytest.raises(RuntimeError, match="no link to the base"):
        _enforcer(monkeypatch, None).escalate("door is blocked")


def test_a_stop_that_works_adds_no_fields(monkeypatch):
    emitter, events = _recorder()
    enforcer = _enforcer(monkeypatch, emitter, lambda: None)
    timer = threading.Timer(0.1, enforcer.acknowledge_escalation)
    timer.start()
    assert enforcer.escalate("door is blocked") is True
    timer.join()
    assert set(events[0]["data"]) == {"type", "reason", "robot_id", "position", "context"}


SCRIPT = """
import sys
from apyrobo.core.robot import Robot
from apyrobo.operations import WebhookEmitter
from apyrobo.safety.enforcer import SafetyEnforcer

def stop():
    raise RuntimeError("no link to the base")

robot = Robot.discover("mock://tb4")
robot.stop = stop
emitter = WebhookEmitter()
emitter.add_target("ops", sys.argv[1])
SafetyEnforcer(robot, webhook_emitter=emitter).escalate("door is blocked")
"""


def test_the_webhook_arrives_when_the_error_ends_the_program():
    got: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        done = subprocess.run(
            [sys.executable, "-c", SCRIPT, f"http://127.0.0.1:{server.server_port}/"],
            capture_output=True, text=True, timeout=60,
        )
    finally:
        server.shutdown()
        server.server_close()
    assert done.returncode == 1
    assert "no link to the base" in done.stderr
    assert [e["data"]["stop_error"] for e in got] == ["no link to the base"]
