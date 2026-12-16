"""Drive-time zone check: a position that stopped updating stops the robot.

ros2:// keeps the last position odometry gave it. When odometry goes silent
mid-move, every watchdog tick would see that same safe point, so the check
also asks how old the position is.
"""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from apyrobo.core.robot import Robot
from apyrobo.mcp_server import build_server
from apyrobo.safety.enforcer import SafetyEnforcer, SafetyPolicy

# A trip raises SafetyViolation on the watchdog's timer thread.
pytestmark = pytest.mark.filterwarnings(
    "ignore::pytest.PytestUnhandledThreadExceptionWarning"
)

REPO = Path(__file__).resolve().parents[1]
ZONE = {"x_min": 1.5, "x_max": 2.5, "y_min": 1.5, "y_max": 2.5}
STALE = "position_stale_during_move"


class SilentRobot:
    """A robot that stays at its last reported position while it drives."""

    def __init__(self, age: Any, move_s: float = 0.3) -> None:
        self._robot = Robot.discover("mock://stale_position")
        self.robot_id = "stale_position"
        self.age = age
        self.move_s = move_s
        self.stopped = threading.Event()
        self.finished = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._robot, name)

    def get_position(self) -> tuple[float, float]:
        return (0.0, 0.0)

    def get_position_age(self) -> Any:
        return self.age() if callable(self.age) else self.age

    def stop(self) -> None:
        self.stopped.set()

    def move(self, x: float, y: float, speed: float | None = None) -> None:
        self.finished = not self.stopped.wait(self.move_s)


def _drive(robot: SilentRobot, **policy: Any) -> SafetyEnforcer:
    policy.setdefault("check_zones_during_move", True)
    policy.setdefault("collision_zones", [ZONE])
    policy.setdefault("watchdog_interval", 0.02)
    enforcer = SafetyEnforcer(robot, policy=SafetyPolicy(  # type: ignore[arg-type]
        name="stale", max_speed=2.0, watchdog_tolerance=100.0, **policy))
    try:
        enforcer.move(4.0, 0.0)
    finally:
        enforcer.stop()
    return enforcer


def _codes(enforcer: SafetyEnforcer) -> list[str]:
    return [i["type"] for i in enforcer.interventions]


def test_a_position_that_stopped_updating_stops_the_robot() -> None:
    robot = SilentRobot(age=1.2)
    enforcer = _drive(robot)
    assert robot.finished is False
    assert _codes(enforcer) == [STALE]
    assert enforcer.drive_time_trips == 1
    record = next(v for v in enforcer.violations if v["type"] == STALE)
    assert record["position"] == (0.0, 0.0)
    assert record["position_age_s"] == 1.2
    assert record["limit_s"] == 1.0
    assert record["commanded"] == (4.0, 0.0)
    assert "has not reported a new position for 1.2 s" in record["message"]
    assert any(e.event_type == "intervention" and e.details["type"] == STALE
               for e in enforcer.audit_log)


def test_the_age_grows_past_the_limit_during_the_move() -> None:
    """Fresh when the move starts, silent from then on."""
    last = time.monotonic()
    robot = SilentRobot(age=lambda: time.monotonic() - last, move_s=5.0)
    started = time.monotonic()
    enforcer = _drive(robot)
    took = time.monotonic() - started
    assert _codes(enforcer) == [STALE]
    assert 0.9 < took < 4.0


def test_an_allowed_area_alone_is_enough() -> None:
    area = {"x_min": -9.0, "x_max": 9.0, "y_min": -9.0, "y_max": 9.0}
    enforcer = _drive(SilentRobot(age=1.2), collision_zones=[], allowed_areas=[area])
    assert _codes(enforcer) == [STALE]


@pytest.mark.parametrize(("interval", "age", "trips"), [
    (0.02, 0.9, False),  # never under 1 s, however short the interval
    (0.6, 1.1, False),   # two intervals are longer than 1 s
    (0.6, 1.3, True),
])
def test_the_limit_is_one_second_or_two_intervals(
    interval: float, age: float, trips: bool,
) -> None:
    robot = SilentRobot(age=age, move_s=max(0.1, interval * 1.5))
    enforcer = _drive(robot, watchdog_interval=interval)
    assert _codes(enforcer) == ([STALE] if trips else [])
    assert robot.finished is not trips


def _raises() -> float:
    raise RuntimeError("no clock")


@pytest.mark.parametrize("age", [None, True, "9", float("nan"), _raises])
def test_an_unknown_age_changes_nothing(age: Any) -> None:
    robot = SilentRobot(age=age, move_s=0.1)
    enforcer = _drive(robot)
    assert _codes(enforcer) == []
    assert robot.finished is True


@pytest.mark.parametrize("policy", [
    pytest.param({"check_zones_during_move": False}, id="check off"),
    pytest.param({"collision_zones": []}, id="nothing to check"),
])
def test_not_checked(policy: dict[str, Any]) -> None:
    robot = SilentRobot(age=99.0, move_s=0.1)
    assert _codes(_drive(robot, **policy)) == []
    assert robot.finished is True


def test_the_mock_robot_does_not_say_how_old_its_position_is() -> None:
    assert Robot.discover("mock://stale_position").get_position_age() is None


def test_a_robot_without_the_method_still_drives() -> None:
    class Bare:
        robot_id = "bare"

        def get_position(self) -> tuple[float, float]:
            return (0.0, 0.0)

    assert SafetyEnforcer(Bare()).get_position_age() is None  # type: ignore[arg-type]


def test_the_mcp_reply_carries_the_code() -> None:
    server = build_server(
        robot_uri="mock://stale_position", no_go_zones=[dict(ZONE)],
        check_zones_during_move=True,
    )
    enforcer = server.toolbox.enforcer
    enforcer.policy.watchdog_interval = 0.02
    robot = enforcer._robot
    stopped, stop = threading.Event(), robot.stop

    def stopping() -> None:
        stopped.set()
        stop()

    robot.stop = stopping  # type: ignore[method-assign]
    robot.move = lambda x, y, speed=None: stopped.wait(5.0)  # type: ignore
    robot.get_position_age = lambda: 1.2  # type: ignore[method-assign]
    server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {},
        "clientInfo": {"name": "t", "version": "0"}}})
    server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"})
    result = server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
        "name": "move_to", "arguments": {"x": 1.0, "y": 0.0}}})["result"]
    assert result["isError"] is True
    text = result["content"][0]["text"]
    assert text.startswith("STOPPED: move_to was stopped by the drive-time zone check: "
                           "The robot has not reported a new position for 1.2 s")
    assert result["structuredContent"]["code"] == STALE
    assert result["structuredContent"]["violation"]["limit_s"] == 1.0


def test_the_docs_give_the_limit_and_the_worst_case() -> None:
    text = (REPO / "docs" / "mcp.md").read_text(encoding="utf-8")
    section = text.split("### Check the drive, not only the plan", 1)[1].split("\n### ", 1)[0]
    section = re.sub(r"\s+", " ", section)
    assert section.count(STALE) == 2
    assert "more than 1 s or two watchdog intervals, whichever is longer" in section
    assert "(4 s by default)" in section
    # Worst case: silence starts just too late for one check, and the next one
    # is an interval away. Limit plus interval.
    default = SafetyPolicy().watchdog_interval
    assert 2 * default == 4 and max(1.0, 2 * default) + default == 6
    assert "up to 6 s after the last message, 3 m at 0.5 m/s" in section
    assert max(1.0, 2 * 0.5) + 0.5 == 1.5
    assert "with `--watchdog-interval 0.5` it takes up to 1.5 s" in section
    assert "tested with mocks, not on a running ROS 2 stack" in section
    assert STALE in (REPO / "docs" / "api_reference.md").read_text(encoding="utf-8")
