"""A stop that comes in while a command is still being checked wins.

Reading the position, or waiting for the planner's route, takes time on a real
robot. The robot used to get the stop first and the move after it, so it drove.
"""

from __future__ import annotations

import threading
from typing import Any

import pytest

from apyrobo.core.robot import Robot
from apyrobo.mcp_server import build_server
from apyrobo.safety.enforcer import SafetyEnforcer, SafetyPolicy, SafetyViolation
from tests.test_mcp_client_loss import move
from tests.test_mcp_stop_during_move import Client, stop, text_of

ZONE = {"x_min": 50, "y_min": 50, "x_max": 51, "y_max": 51}


class _Robot:
    """Wraps mock://, records the commands, and holds one read until released."""

    def __init__(self, hold: str | None = None) -> None:
        self._inner = Robot.discover("mock://stop-during-checks")
        self.hold = hold
        self.checking = threading.Event()
        self.release = threading.Event()
        self.sent: list[str] = []
        if hold == "plan_path":
            self.plans_own_path = True

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _wait(self, name: str) -> None:
        if self.hold == name and not self.release.is_set():
            self.checking.set()
            assert self.release.wait(10)

    def get_position(self) -> tuple[float, float]:
        self._wait("get_position")
        return self._inner.get_position()

    def plan_path(self, x: float, y: float) -> list[tuple[float, float]]:
        self._wait("plan_path")
        return [(0.0, 0.0), (x, y)]

    def move(self, **kwargs: Any) -> None:
        self.sent.append("move")
        self._inner.move(**kwargs)

    def rotate(self, **kwargs: Any) -> None:
        self.sent.append("rotate")
        self._inner.rotate(**kwargs)

    def stop(self) -> None:
        self.sent.append("stop")
        self._inner.stop()

    def cancel(self) -> None:
        self.sent.append("cancel")
        self._inner.cancel()


def _run_while_checking(robot: _Robot, command: Any, interrupt: Any) -> list[Exception]:
    """Start *command* on a thread, call *interrupt* during its checks."""
    raised: list[Exception] = []

    def run() -> None:
        try:
            command()
        except Exception as exc:
            raised.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert robot.checking.wait(10)
    interrupt()
    robot.release.set()
    thread.join(10)
    assert not thread.is_alive()
    return raised


@pytest.mark.parametrize("hold", ["get_position", "plan_path"])
@pytest.mark.parametrize("how", ["stop", "cancel"])
def test_a_stop_during_the_checks_keeps_the_move_from_being_sent(hold: str, how: str) -> None:
    robot = _Robot(hold)
    enforcer = SafetyEnforcer(robot, policy=SafetyPolicy(collision_zones=[ZONE]))
    raised = _run_while_checking(
        robot, lambda: enforcer.move(x=2.0, y=0.0), getattr(enforcer, how),
    )
    assert [type(exc) for exc in raised] == [SafetyViolation]
    assert "stop came in while this move was being checked" in str(raised[0])
    assert robot.sent == [how]
    assert enforcer.moves_sent == 0
    assert enforcer.violations[-1]["type"] == "stopped_before_start"
    assert enforcer.audit_log[-1].details["command"] == "move"
    # Nothing is left behind that would stop the robot again later.
    assert enforcer._move_timer is None
    assert enforcer._watchdog_timer is None


def test_the_next_move_after_the_stop_is_sent() -> None:
    robot = _Robot("get_position")
    enforcer = SafetyEnforcer(robot, policy=SafetyPolicy(collision_zones=[ZONE]))
    assert _run_while_checking(robot, lambda: enforcer.move(x=2.0, y=0.0), enforcer.stop)
    enforcer.move(x=1.0, y=0.0)
    enforcer.rotate(angle_rad=0.5)
    assert robot.sent == ["stop", "move", "rotate"]
    enforcer.stop()


def test_a_stop_during_the_checks_keeps_the_turn_from_being_sent() -> None:
    robot = _Robot()
    enforcer = SafetyEnforcer(robot)
    record = enforcer._record_audit

    def slow_record(event_type: str, details: dict[str, Any]) -> None:
        record(event_type, details)
        if not robot.release.is_set():
            robot.checking.set()
            assert robot.release.wait(10)

    enforcer._record_audit = slow_record  # type: ignore[method-assign]
    # Faster than the policy allows, so the clamp is recorded before the turn.
    raised = _run_while_checking(
        robot, lambda: enforcer.rotate(angle_rad=1.0, speed=99.0), enforcer.stop,
    )
    assert [type(exc) for exc in raised] == [SafetyViolation]
    assert robot.sent == ["stop"]
    assert enforcer.violations[-1] == {
        "type": "stopped_before_start", "command": "rotate",
    }


def test_apyrobo_mcp_says_stopped_and_sends_no_move() -> None:
    server = build_server("mock://stop-during-checks", no_go_zones=[ZONE])
    robot = _Robot("get_position")
    server.toolbox.enforcer._robot = robot
    client = Client(server)
    try:
        client.send(move())
        assert robot.checking.wait(10)
        client.send(stop())
        while "stop" not in robot.sent:
            threading.Event().wait(0.01)
        robot.release.set()
        moved = client.reply(2)
        assert moved["result"]["isError"] is True
        assert text_of(moved).startswith("STOPPED: a stop request arrived during move_to")
        assert "was not sent" in text_of(moved)
        assert client.reply(4)["result"]["isError"] is False
        assert "move" not in robot.sent
    finally:
        robot.release.set()
        client.close()
