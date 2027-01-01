"""mujoco:// move() and rotate() no longer return as if they had arrived.

At the sim-time deadline move() logged a warning and returned, rotate()
returned silently, so navigate_to reported success and a following pick ran
away from the target. A move or rotate that times out, is stopped or loses
its connection now raises; one that arrives still returns quietly.
"""

from __future__ import annotations

import threading
import time

import pytest

pytest.importorskip("mujoco")

from apyrobo.core.robot import Robot
from apyrobo.sim.mujoco_bridge import MuJoCoBridgeAdapter


def _cut_drive(adapter: MuJoCoBridgeAdapter, actuator: str) -> None:
    """Make one position servo produce no force: that axis can no longer move."""
    aid = adapter._aid[actuator]
    with adapter._lock:
        adapter._model.actuator_gainprm[aid, 0] = 0.0
        adapter._model.actuator_biasprm[aid, 1] = 0.0
        adapter._model.actuator_biasprm[aid, 2] = 0.0


@pytest.fixture
def stuck_x():
    a = MuJoCoBridgeAdapter("stuck_x_bot")
    _cut_drive(a, "drive_x")
    yield a
    a.shutdown()


def test_a_move_that_never_arrives_raises(stuck_x):
    with pytest.raises(TimeoutError, match=r"move\(1.00, 0.00\) did not arrive"):
        stuck_x.move(1.0, 0.0)
    assert stuck_x.is_moving is False


def test_the_error_says_where_the_robot_is(stuck_x):
    with pytest.raises(TimeoutError) as info:
        stuck_x.move(1.0, 0.0)
    x, y = stuck_x.get_position()
    assert abs(x) < 0.5
    assert f"({x:.2f}, {y:.2f})" in str(info.value)


def test_robot_move_raises_too():
    robot = Robot.discover("mujoco://stuck_robot_bot")
    try:
        _cut_drive(robot._adapter, "drive_x")
        with pytest.raises(TimeoutError):
            robot.move(1.0, 0.0)
    finally:
        robot._adapter.shutdown()


def test_a_rotate_that_never_settles_raises():
    a = MuJoCoBridgeAdapter("stuck_turn_bot")
    try:
        _cut_drive(a, "drive_yaw")
        with pytest.raises(TimeoutError, match=r"rotate\(0.50\)"):
            a.rotate(0.5)
        assert a.is_moving is False
    finally:
        a.shutdown()


def test_a_move_ended_by_stop_says_so():
    a = MuJoCoBridgeAdapter("stopped_bot", realtime=True)
    try:
        errors: list[BaseException] = []

        def long_move():
            try:
                a.move(4.0, 0.0, speed=0.3)
            except BaseException as exc:
                errors.append(exc)

        t = threading.Thread(target=long_move)
        t.start()
        time.sleep(0.4)
        a.stop()
        t.join(timeout=3.0)
        assert not t.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], RuntimeError)
        assert "stopped by stop()" in str(errors[0])
    finally:
        a.shutdown()


def test_a_move_ended_by_disconnect_raises_connection_error():
    a = MuJoCoBridgeAdapter("cut_bot", realtime=True)
    try:
        errors: list[BaseException] = []

        def long_move():
            try:
                a.move(4.0, 0.0, speed=0.3)
            except BaseException as exc:
                errors.append(exc)

        t = threading.Thread(target=long_move)
        t.start()
        time.sleep(0.4)
        a.disconnect()
        t.join(timeout=3.0)
        assert not t.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], ConnectionError)
        assert "disconnected during" in str(errors[0])
    finally:
        a.shutdown()


def test_a_move_that_arrives_still_returns_quietly():
    a = MuJoCoBridgeAdapter("arrive_bot")
    try:
        a.move(1.0, 0.5)
        x, y = a.get_position()
        assert abs(x - 1.0) < 0.1 and abs(y - 0.5) < 0.1
        # A stop after an arrival does not poison the next move.
        a.stop()
        a.move(0.5, 0.5)
        a.rotate(0.5)
    finally:
        a.shutdown()


def test_a_move_that_arrives_on_its_deadline_is_an_arrival():
    # No grace: the deadline falls as the setpoint reaches the goal. The robot
    # is then inside the arrival tolerance, so this is an arrival, not a miss.
    a = MuJoCoBridgeAdapter("no_grace_bot", move_timeout_extra=0.0)
    try:
        a.move(5.0, 0.0)
        a.move(5.0, 0.0)  # already there
        x, _ = a.get_position()
        assert abs(x - 5.0) < 0.05
    finally:
        a.shutdown()
