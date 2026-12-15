"""Drive-time zone check: SafetyPolicy(check_zones_during_move=True).

The target and the planned route are checked before a move is sent; this
check runs on each watchdog tick during the move, on the position the robot
reports, so a robot that is driven or drifts into a no-go zone (or out of
every allowed area) is stopped mid-move.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from apyrobo.core.robot import Robot
from apyrobo.safety.enforcer import SafetyEnforcer, SafetyPolicy, SafetyViolation

# A trip raises SafetyViolation on the watchdog's timer thread, as the
# odometry watchdog already does; the tests check what it recorded.
pytestmark = pytest.mark.filterwarnings(
    "ignore::pytest.PytestUnhandledThreadExceptionWarning"
)


class PathRobot:
    """A robot whose move() follows *path* (fraction done -> position)."""

    def __init__(self, path: Any, start: tuple[float, float] = (0.0, 0.0),
                 steps: int = 40, step_s: float = 0.01) -> None:
        self._robot = Robot.discover("mock://drive_time_zones")
        self.robot_id = "drive_time_zones"
        self.position: Any = start
        self.stopped = threading.Event()
        self.path = path
        self.steps = steps
        self.step_s = step_s

    def __getattr__(self, name: str) -> Any:
        return getattr(self._robot, name)

    def get_position(self) -> Any:
        return self.position

    def stop(self) -> None:
        self.stopped.set()

    def move(self, x: float, y: float, speed: float | None = None) -> None:
        for i in range(1, self.steps + 1):
            if self.stopped.is_set():
                return
            self.position = self.path(i / self.steps)
            time.sleep(self.step_s)


def _policy(**kw: Any) -> SafetyPolicy:
    kw.setdefault("check_zones_during_move", True)
    kw.setdefault("watchdog_tolerance", 100.0)
    return SafetyPolicy(name="drive_time", max_speed=2.0, watchdog_interval=0.01, **kw)


def _line(a: tuple[float, float], b: tuple[float, float]) -> Any:
    return lambda t: (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _detour(t: float) -> tuple[float, float]:
    """(0, 0) to (4, 0) by way of (2, 2): the straight line stays clear of a
    zone around (2, 2), the drive does not."""
    if t <= 0.5:
        return _line((0.0, 0.0), (2.0, 2.0))(t * 2)
    return _line((2.0, 2.0), (4.0, 0.0))((t - 0.5) * 2)


def _codes(enforcer: SafetyEnforcer) -> list[str]:
    return [i["type"] for i in enforcer.interventions]


def _run(enforcer: SafetyEnforcer, x: float, y: float) -> None:
    try:
        enforcer.move(x, y)
        time.sleep(0.05)  # let a last tick run
    finally:
        enforcer.stop()


ZONE = {"x_min": 1.5, "x_max": 2.5, "y_min": 1.5, "y_max": 2.5}


def test_entering_a_zone_mid_move_stops_the_robot_with_the_code() -> None:
    robot = PathRobot(_detour)
    enforcer = SafetyEnforcer(robot, policy=_policy(collision_zones=[ZONE]))  # type: ignore[arg-type]
    _run(enforcer, 4.0, 0.0)
    assert robot.stopped.is_set()
    assert "zone_entered_during_move" in _codes(enforcer)
    record = next(v for v in enforcer.violations if v["type"] == "zone_entered_during_move")
    assert record["zone"] == ZONE
    x, y = record["position"]
    assert 1.5 <= x <= 2.5 and 1.5 <= y <= 2.5
    assert "odometry" in record["message"]
    assert any(e.event_type == "intervention" and e.details["type"] == "zone_entered_during_move"
               for e in enforcer.audit_log)
    # Stopped before the end of the drive.
    assert robot.position != (4.0, 0.0)


def test_off_by_default() -> None:
    assert SafetyPolicy().check_zones_during_move is False
    robot = PathRobot(_detour)
    enforcer = SafetyEnforcer(  # type: ignore[arg-type]
        robot, policy=_policy(collision_zones=[ZONE], check_zones_during_move=False),
    )
    _run(enforcer, 4.0, 0.0)
    assert "zone_entered_during_move" not in _codes(enforcer)
    assert robot.position == (4.0, 0.0)


def test_a_drive_that_stays_clear_is_not_stopped() -> None:
    robot = PathRobot(_line((0.0, 0.0), (4.0, 0.0)))
    enforcer = SafetyEnforcer(robot, policy=_policy(collision_zones=[ZONE]))  # type: ignore[arg-type]
    _run(enforcer, 4.0, 0.0)
    assert _codes(enforcer) == []
    assert robot.position == (4.0, 0.0)


def test_starting_inside_a_zone_does_not_trip() -> None:
    zone = {"x_min": -1.0, "x_max": 1.0, "y_min": -1.0, "y_max": 1.0}
    robot = PathRobot(_line((0.0, 0.0), (4.0, 0.0)), start=(0.0, 0.0))
    enforcer = SafetyEnforcer(robot, policy=_policy(collision_zones=[zone]))  # type: ignore[arg-type]
    enforcer._check_path = lambda x, y: None  # type: ignore[method-assign]  # route leaves the zone
    _run(enforcer, 4.0, 0.0)
    assert _codes(enforcer) == []
    assert robot.position == (4.0, 0.0)


def test_a_zone_left_and_entered_again_trips() -> None:
    zone = {"x_min": -1.0, "x_max": 1.0, "y_min": -1.0, "y_max": 1.0}
    robot = PathRobot(_line((0.0, 0.0), (3.0, 0.0)), start=(0.0, 0.0))
    enforcer = SafetyEnforcer(robot, policy=_policy(collision_zones=[zone]))  # type: ignore[arg-type]
    enforcer._check_path = lambda x, y: None  # type: ignore[method-assign]
    enforcer._last_commanded_position = (3.0, 0.0)
    enforcer._note_zones_at_start()
    robot.position = (2.0, 0.0)
    enforcer._check_zones_now(robot.position)  # left the zone: no trip
    robot.position = (0.5, 0.0)
    with pytest.raises(SafetyViolation, match="entered collision zone"):
        enforcer._check_zones_now(robot.position)
    assert robot.stopped.is_set()


def test_leaving_every_allowed_area_mid_move_stops_the_robot() -> None:
    area = {"x_min": -1.0, "x_max": 5.0, "y_min": -1.0, "y_max": 1.0}
    robot = PathRobot(_detour)
    enforcer = SafetyEnforcer(robot, policy=_policy(allowed_areas=[area]))  # type: ignore[arg-type]
    _run(enforcer, 4.0, 0.0)
    assert robot.stopped.is_set()
    assert "left_allowed_area_during_move" in _codes(enforcer)
    record = next(v for v in enforcer.violations if v["type"] == "left_allowed_area_during_move")
    assert record["allowed_areas"] == [area]
    assert record["position"][1] > 1.0


def test_starting_outside_the_allowed_areas_does_not_trip_until_inside_once() -> None:
    area = {"x_min": 2.0, "x_max": 6.0, "y_min": -1.0, "y_max": 1.0}
    robot = PathRobot(_line((0.0, 0.0), (4.0, 0.0)), start=(0.0, 0.0))
    enforcer = SafetyEnforcer(robot, policy=_policy(allowed_areas=[area]))  # type: ignore[arg-type]
    enforcer._check_path = lambda x, y: None  # type: ignore[method-assign]
    _run(enforcer, 4.0, 0.0)
    assert _codes(enforcer) == []
    assert robot.position == (4.0, 0.0)


def test_polygon_zone_entered_mid_move() -> None:
    triangle = {"points": [[1.0, 1.5], [3.0, 1.5], [2.0, 2.5]]}
    robot = PathRobot(_detour)
    enforcer = SafetyEnforcer(robot, policy=_policy(collision_zones=[triangle]))  # type: ignore[arg-type]
    _run(enforcer, 4.0, 0.0)
    assert robot.stopped.is_set()
    record = next(v for v in enforcer.violations if v["type"] == "zone_entered_during_move")
    assert record["zone"] == triangle


def test_polygon_allowed_area_left_mid_move() -> None:
    # An L: the bottom strip and a left column. The detour leaves it.
    ell = {"points": [[-1, -1], [5, -1], [5, 1], [1, 1], [1, 3], [-1, 3]]}
    robot = PathRobot(_detour)
    enforcer = SafetyEnforcer(robot, policy=_policy(allowed_areas=[ell]))  # type: ignore[arg-type]
    _run(enforcer, 4.0, 0.0)
    assert robot.stopped.is_set()
    assert "left_allowed_area_during_move" in _codes(enforcer)


def test_a_position_that_is_not_numbers_does_not_fail_the_move() -> None:
    robot = PathRobot(lambda t: (float("nan"), float("nan")))
    enforcer = SafetyEnforcer(  # type: ignore[arg-type]
        robot, policy=_policy(collision_zones=[ZONE], watchdog_tolerance=float("inf")),
    )
    enforcer._check_path = lambda x, y: None  # type: ignore[method-assign]
    _run(enforcer, 4.0, 0.0)
    assert "zone_entered_during_move" not in _codes(enforcer)
    assert enforcer.violations == []


def _fail_reads(robot: PathRobot, failing: Any) -> list[int]:
    """Make the n-th position read (from 1) raise when failing(n), counting
    from when the robot has left its start: earlier reads are not ticks."""
    reads: list[int] = []
    good, start = robot.get_position, robot.position

    def get_position() -> Any:
        if robot.position == start:
            return good()
        reads.append(len(reads) + 1)
        if failing(reads[-1]):
            raise RuntimeError("odometry unavailable")
        return good()

    robot.get_position = get_position  # type: ignore[method-assign]
    return reads


@pytest.mark.parametrize("failing", [
    pytest.param(lambda n: n == 1, id="one read"),
    pytest.param(lambda n: n % 2 == 0, id="every other read"),
])
def test_a_failed_read_mid_move_does_not_end_the_zone_check(failing: Any) -> None:
    robot = PathRobot(_detour)
    reads = _fail_reads(robot, failing)
    enforcer = SafetyEnforcer(robot, policy=_policy(collision_zones=[ZONE]))  # type: ignore[arg-type]
    _run(enforcer, 4.0, 0.0)
    assert len(reads) > 1
    assert _codes(enforcer) == ["zone_entered_during_move"]
    assert robot.position != (4.0, 0.0)  # stopped before the end of the drive


def test_a_failed_read_mid_move_does_not_end_the_odometry_watchdog() -> None:
    """The plain divergence check, with the zone check off."""
    # Two thirds of the way there, then back to the start.
    robot = PathRobot(lambda t: (4.0 * min(t, 4 / 3 - t), 0.0))
    _fail_reads(robot, lambda n: n == 1)
    policy = _policy(check_zones_during_move=False, watchdog_tolerance=0.5)
    enforcer = SafetyEnforcer(robot, policy=policy)  # type: ignore[arg-type]
    _run(enforcer, 4.0, 0.0)
    assert _codes(enforcer) == ["watchdog_triggered"]
    assert robot.stopped.is_set()


def test_a_failed_read_skips_the_tick_and_warns_once(caplog: pytest.LogCaptureFixture) -> None:
    robot = PathRobot(_line((0.0, 0.0), (4.0, 0.0)))
    enforcer = SafetyEnforcer(robot, policy=_policy(collision_zones=[ZONE]))  # type: ignore[arg-type]
    enforcer._last_commanded_position = (4.0, 0.0)
    scheduled: list[int] = []
    enforcer._reschedule_watchdog = lambda: scheduled.append(1)  # type: ignore[method-assign]
    down = [True]
    _fail_reads(robot, lambda n: down[0])
    robot.position = (1.0, 0.0)
    # Start position unreadable: the move is not refused for it.
    enforcer._note_zones_at_start()
    assert enforcer._zones_at_start is None

    def warnings() -> int:
        return sum("Watchdog could not read" in r.getMessage() for r in caplog.records)

    caplog.clear()
    enforcer._watchdog_check()
    enforcer._watchdog_check()
    assert len(scheduled) == 2
    assert warnings() == 1  # not one per tick while it stays down
    down[0] = False
    enforcer._watchdog_check()
    down[0] = True
    enforcer._watchdog_check()
    assert len(scheduled) == 4
    assert warnings() == 2  # a new failure is worth a new line
    assert not robot.stopped.is_set()
    assert enforcer.violations == []


def test_a_trip_still_ends_the_checks() -> None:
    robot = PathRobot(_detour)
    enforcer = SafetyEnforcer(robot, policy=_policy(collision_zones=[ZONE]))  # type: ignore[arg-type]
    enforcer._last_commanded_position = (4.0, 0.0)
    enforcer._note_zones_at_start()
    enforcer._watchdog_active = True
    robot.position = (2.0, 2.0)
    with pytest.raises(SafetyViolation, match="entered collision zone"):
        enforcer._watchdog_check()
    assert not enforcer._watchdog_active
    assert enforcer._watchdog_timer is None


def test_first_good_read_is_the_baseline_when_the_start_read_failed() -> None:
    zone = {"x_min": -1.0, "x_max": 1.0, "y_min": -1.0, "y_max": 1.0}
    robot = PathRobot(_line((0.0, 0.0), (4.0, 0.0)))
    enforcer = SafetyEnforcer(robot, policy=_policy(collision_zones=[zone]))  # type: ignore[arg-type]
    enforcer._last_commanded_position = (4.0, 0.0)
    enforcer._zones_at_start = None
    enforcer._check_zones_now((0.0, 0.0))  # inside: becomes the baseline
    enforcer._check_zones_now((0.5, 0.0))  # still inside: no trip
    assert not robot.stopped.is_set()
