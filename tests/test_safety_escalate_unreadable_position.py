"""escalate() asks for help even when the robot's position cannot be read."""

from __future__ import annotations

import threading
from typing import Any

import pytest

from apyrobo.core.robot import Robot
from apyrobo.operations import WebhookEmitter
from apyrobo.safety.enforcer import SafetyEnforcer, SafetyPolicy, SafetyViolation


class Harness:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, timeout: float = 0.05) -> None:
        self.robot = Robot.discover("mock://tb4")
        self.calls: list[str] = []
        real_stop, real_move = self.robot.stop, self.robot.move

        def stop() -> None:
            self.calls.append("stop")
            real_stop()

        def move(*args: Any, **kwargs: Any) -> None:
            self.calls.append("move")
            real_move(*args, **kwargs)

        monkeypatch.setattr(self.robot, "stop", stop)
        monkeypatch.setattr(self.robot, "move", move)
        self.events: list[dict[str, Any]] = []
        emitter = WebhookEmitter()
        emitter.add_callback("test", self.events.append)
        self.enforcer = SafetyEnforcer(
            self.robot,
            policy=SafetyPolicy(name="esc", escalation_timeout=timeout),
            webhook_emitter=emitter,
        )


def _unreadable() -> tuple[float, float]:
    raise RuntimeError("no state from the robot yet")


def test_the_webhook_goes_out_with_a_null_position(monkeypatch, caplog):
    h = Harness(monkeypatch)
    monkeypatch.setattr(h.robot, "get_position", _unreadable)

    assert h.enforcer.escalate("door is blocked", {"door": 3}) is False

    assert h.calls == ["stop"]
    assert [e["event_type"] for e in h.events] == ["safety_escalation"]
    data = h.events[0]["data"]
    assert data["position"] is None
    assert (data["reason"], data["context"]) == ("door is blocked", {"door": 3})
    assert "no state from the robot yet" in caplog.text
    assert [e.event_type for e in h.enforcer.audit_log] == ["escalation", "escalation_timeout"]
    assert not h.enforcer.is_escalation_pending


def test_a_person_can_still_acknowledge(monkeypatch):
    h = Harness(monkeypatch, timeout=5.0)
    monkeypatch.setattr(h.robot, "get_position", _unreadable)
    timer = threading.Timer(0.1, h.enforcer.acknowledge_escalation)
    timer.start()
    assert h.enforcer.escalate("door is blocked") is True
    timer.join()


def test_a_readable_position_is_still_sent(monkeypatch):
    h = Harness(monkeypatch)
    h.enforcer.escalate("door is blocked")
    assert h.events[0]["data"]["position"] == h.robot.get_position()


def test_a_move_still_being_checked_is_not_sent_after_an_escalation(monkeypatch):
    h = Harness(monkeypatch)
    reading, go_on = threading.Event(), threading.Event()
    real = h.robot.get_position
    main = threading.current_thread()

    def slow_for_the_move() -> tuple[float, float]:
        if threading.current_thread() is not main:
            reading.set()
            go_on.wait(5)
        return real()

    monkeypatch.setattr(h.robot, "get_position", slow_for_the_move)
    errors: list[Exception] = []

    def drive() -> None:
        try:
            h.enforcer.move(1.0, 0.0, speed=0.3)
        except SafetyViolation as e:
            errors.append(e)

    mover = threading.Thread(target=drive)
    mover.start()
    assert reading.wait(5), "the move never read the position"
    h.enforcer.escalate("door is blocked")
    go_on.set()
    mover.join(5)

    assert h.calls == ["stop"]
    assert len(errors) == 1
    assert h.enforcer.violations[-1]["type"] == "stopped_before_start"
