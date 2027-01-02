"""Once a move has arrived, the enforcer no longer stops the robot for it.

The move timeout fired 120 s after the last move was sent, also when the robot
had arrived long ago and was turning, and the watchdog stopped a robot that
somebody else drove away after the agent's move was over.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest

from apyrobo.core.robot import Robot
from apyrobo.mcp_server import build_server
from apyrobo.safety.enforcer import SafetyEnforcer, SafetyPolicy


class _Robot:
    """Arrives at once, unless *lands* (where move() leaves it) says otherwise."""

    def __init__(self) -> None:
        self._inner = Robot.discover("mock://watch-ends-on-arrival")
        self.position: Any = (0.0, 0.0)
        self.lands: tuple[float, float] | None = None
        self.block: threading.Event | None = None
        self.error: Exception | None = None
        self.stopped = threading.Event()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def get_position(self) -> Any:
        if isinstance(self.position, Exception):
            raise self.position
        return self.position

    def move(self, x: float, y: float, speed: float | None = None) -> None:
        self.position = (x, y) if self.lands is None else self.lands
        if self.block is not None:
            self.block.wait(5)
        if self.error is not None:
            raise self.error

    def stop(self) -> None:
        self.stopped.set()
        if self.block is not None:
            self.block.set()


def _enforcer(robot: _Robot, **limits: Any) -> SafetyEnforcer:
    limits.setdefault("watchdog_interval", 60.0)
    return SafetyEnforcer(robot, policy=SafetyPolicy(**limits))  # type: ignore[arg-type]


def _types(enforcer: SafetyEnforcer) -> list[str]:
    return [i["type"] for i in enforcer.interventions]


# -- the move timeout ----------------------------------------------------

# The timer starts before the last pre-send check, so a timeout shorter than
# a busy CI runner's scheduling gap fires before the move is sent and the move
# is refused instead. One second leaves that gap room; the robot in the test
# that needs a running move blocks for five.
_TIMEOUT = 1.0


def test_the_timeout_leaves_a_robot_alone_that_has_arrived() -> None:
    robot = _Robot()
    enforcer = _enforcer(robot, move_timeout=_TIMEOUT)
    enforcer.move(1.0, 0.0)
    robot.position = (4.0, 0.0)  # driven on by somebody else
    assert not robot.stopped.wait(_TIMEOUT + 0.5)
    assert _types(enforcer) == []
    enforcer.stop()


def test_the_timeout_sees_a_late_arrival() -> None:
    robot = _Robot()
    robot.lands = (0.0, 0.0)  # move() returns at once, still at the start
    enforcer = _enforcer(robot, move_timeout=_TIMEOUT)
    enforcer.move(3.0, 0.0)
    robot.position = (2.8, 0.0)
    assert not robot.stopped.wait(_TIMEOUT + 0.5)
    enforcer.stop()


@pytest.mark.parametrize("where", [(1.0, 0.0), (float("nan"), 0.0), OSError("no position")])
def test_the_timeout_stops_a_robot_that_has_not_arrived(where: Any) -> None:
    robot = _Robot()
    robot.lands = (1.0, 0.0)
    enforcer = _enforcer(robot, move_timeout=_TIMEOUT)
    enforcer.move(3.0, 0.0)
    robot.position = where
    assert robot.stopped.wait(5)
    assert _types(enforcer) == ["move_timeout"]
    enforcer.stop()


def test_the_timeout_stops_a_move_still_running_next_to_its_target() -> None:
    robot = _Robot()
    robot.lands = (2.9, 0.0)
    robot.block = threading.Event()
    enforcer = _enforcer(robot, move_timeout=_TIMEOUT)
    enforcer.move(3.0, 0.0)  # returns only because the timeout stops it
    assert robot.stopped.is_set()
    assert _types(enforcer) == ["move_timeout"]
    enforcer.stop()


def test_the_timeout_still_stops_after_a_failed_move() -> None:
    robot = _Robot()
    robot.error = RuntimeError("goal aborted")
    enforcer = _enforcer(robot, move_timeout=_TIMEOUT)
    with pytest.raises(RuntimeError):
        enforcer.move(1.0, 0.0)
    assert robot.stopped.wait(5)
    enforcer.stop()


# -- end_watch_if_arrived() ----------------------------------------------


@pytest.mark.parametrize(
    ("where", "ended"),
    [
        ((3.0, 0.4), True),
        ((3.0, 0.6), False),
        ((float("nan"), 0.0), False),
        (OSError("no position"), False),
    ],
)
def test_the_watch_ends_only_at_the_target(where: Any, ended: bool) -> None:
    robot = _Robot()
    enforcer = _enforcer(robot)
    assert enforcer.end_watch_if_arrived() is False  # nothing to end yet
    enforcer.move(3.0, 0.0)
    robot.position = where
    assert enforcer.end_watch_if_arrived() is ended
    assert enforcer._watchdog_active is not ended
    assert (enforcer._move_timer is None) is ended
    assert not robot.stopped.is_set()
    enforcer.stop()


def test_the_watch_goes_on_after_a_failed_move() -> None:
    robot = _Robot()
    robot.error = RuntimeError("goal aborted")
    enforcer = _enforcer(robot)
    with pytest.raises(RuntimeError):
        enforcer.move(3.0, 0.0)
    assert enforcer.end_watch_if_arrived() is False
    assert enforcer._watchdog_active
    enforcer.stop()


# -- apyrobo mcp ---------------------------------------------------------


@pytest.fixture
def server() -> Any:
    server = build_server("mock://watch-ends-on-arrival-mcp")
    enforcer = server.toolbox.enforcer
    enforcer.policy.watchdog_interval = 0.05
    yield server
    enforcer.stop()


def _call(server: Any, name: str, **arguments: Any) -> None:
    reply = server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    })
    assert reply["result"]["isError"] is False, reply


def _move_to(server: Any) -> None:
    _call(server, "move_to", x=1.0, y=0.0)


def _execute_task(server: Any) -> None:
    _call(server, "execute_task", task="go to (1, 0)")


@pytest.mark.parametrize("drive", [_move_to, _execute_task])
@pytest.mark.parametrize("zones", [False, True])
def test_mcp_does_not_stop_the_next_driver(
    server: Any, monkeypatch: pytest.MonkeyPatch, drive: Callable[[Any], None], zones: bool
) -> None:
    robot, enforcer = server.toolbox.robot, server.toolbox.enforcer
    enforcer.policy.check_zones_during_move = zones
    stops: list[bool] = []
    drive(server)
    monkeypatch.setattr(robot, "stop", lambda: stops.append(True))
    robot.move(x=5.0, y=0.0)  # not through the server
    time.sleep(0.3)
    assert stops == []
    assert _types(enforcer) == []


def test_mcp_goes_on_watching_a_move_that_returned_early(
    server: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    robot = server.toolbox.robot
    stopped = threading.Event()
    where = [(0.0, 0.0)]
    monkeypatch.setattr(robot, "move", lambda **_: None)
    monkeypatch.setattr(robot, "get_position", lambda: where[0])
    monkeypatch.setattr(robot, "stop", stopped.set)
    _move_to(server)
    where[0] = (-5.0, 0.0)  # drives the wrong way
    assert stopped.wait(5)


# -- the watchdog's thread -----------------------------------------------


@pytest.mark.filterwarnings("error::pytest.PytestUnhandledThreadExceptionWarning")
@pytest.mark.parametrize("stop_fails", [False, True])
def test_a_watchdog_stop_prints_no_traceback(
    stop_fails: bool, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    raised: list[Any] = []
    monkeypatch.setattr(threading, "excepthook", raised.append)
    robot = _Robot()
    enforcer = _enforcer(robot, watchdog_interval=0.05)

    def stop() -> None:
        robot.stopped.set()
        if stop_fails:
            raise OSError("link down")

    with caplog.at_level(logging.ERROR):
        enforcer.move(1.0, 0.0)
        monkeypatch.setattr(robot, "stop", stop)
        robot.position = (9.0, 0.0)
        assert robot.stopped.wait(5)
        time.sleep(0.2)
    assert raised == []
    assert ("link down" in caplog.text) is stop_fails
    assert "E-STOP triggered" in caplog.text
    monkeypatch.undo()
    enforcer.stop()
