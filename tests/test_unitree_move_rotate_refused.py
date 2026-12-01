"""unitree:// refuses move and rotate instead of sending an open-ended walk.

Robot.move(x, y) and the safety checks around it treat (x, y) as a target. The
Unitree SDK call the adapter sent, SportClient.Move(vx, vy, vyaw), is a
velocity with no end: the robot walked (or turned) until stop(), while the
adapter reported the target as reached at once. Until the adapter can stop at
a target, move and rotate raise NotImplementedError before sending anything.
stop() still sends StopMove.
"""

from __future__ import annotations

import re

import pytest

from apyrobo.core import unitree_adapter
from apyrobo.core.robot import Robot
from apyrobo.core.unitree_adapter import UnitreeAdapter


class FakeSportClient:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def Move(self, vx: float, vy: float, vyaw: float) -> None:  # noqa: N802 - SDK name
        self.calls.append("Move")

    def StopMove(self) -> None:  # noqa: N802 - SDK name
        self.calls.append("StopMove")


@pytest.fixture
def go2(monkeypatch: pytest.MonkeyPatch) -> tuple[UnitreeAdapter, FakeSportClient]:
    monkeypatch.setattr(unitree_adapter, "_UNITREE_SDK_AVAILABLE", True)
    adapter = UnitreeAdapter("go2@192.168.1.10")
    client = FakeSportClient()
    adapter._sport_client = client  # what a successful connect() leaves behind
    return adapter, client


@pytest.mark.parametrize("speed", [None, 0.5, -0.5, 100.0])
def test_move_is_refused_and_sends_nothing(go2, speed):
    adapter, client = go2
    before = (adapter._state_data.x, adapter._state_data.y)
    with pytest.raises(NotImplementedError, match=r"move is not supported on unitree://"):
        adapter.move(2.0, -1.0, speed=speed)
    assert "Move" not in client.calls
    assert (adapter._state_data.x, adapter._state_data.y) == before


@pytest.mark.parametrize("speed", [None, 0.4, -0.4])
def test_rotate_is_refused_and_sends_nothing(go2, speed):
    adapter, client = go2
    before = adapter._state_data.yaw
    with pytest.raises(NotImplementedError, match=r"rotate is not supported on unitree://"):
        adapter.rotate(1.57, speed=speed)
    assert "Move" not in client.calls
    assert adapter._state_data.yaw == before


def test_the_refusal_says_why_and_what_still_works(go2):
    adapter, _ = go2
    with pytest.raises(NotImplementedError) as exc_info:
        adapter.move(1.0, 0.0)
    message = str(exc_info.value)
    assert "did not move" in message
    assert "velocity with no end" in message
    assert "stop()" in message


def test_stop_still_sends_stop_move(go2):
    adapter, client = go2
    with pytest.raises(NotImplementedError):
        adapter.move(1.0, 0.0)
    adapter.stop()
    assert client.calls == ["StopMove"]


def test_refused_before_connect_and_without_the_sdk(monkeypatch):
    # The reason is the same whatever the setup, so it comes first: nobody
    # installs the SDK or connects only to learn that move is not supported.
    monkeypatch.setattr(unitree_adapter, "_UNITREE_SDK_AVAILABLE", False)
    adapter = UnitreeAdapter("go2")
    with pytest.raises(NotImplementedError):
        adapter.move(1.0, 0.0)
    with pytest.raises(NotImplementedError):
        adapter.rotate(0.5)


def test_robot_move_on_unitree_raises_and_position_is_unchanged(go2):
    adapter, client = go2
    robot = Robot("unitree://go2@192.168.1.10", adapter)
    before = robot.get_position()
    with pytest.raises(NotImplementedError):
        robot.move(1.0, 0.0)
    assert "Move" not in client.calls
    assert robot.get_position() == before


def test_usage_docstring_does_not_show_a_move():
    doc = UnitreeAdapter.__doc__ or ""
    usage = doc.split("Usage::", 1)[1].split("\n\n    ", 2)
    usage_block = "\n".join(usage[:2])
    assert "await" not in usage_block
    assert "robot.connect()" in usage_block
    assert not re.search(r"robot\.(move|rotate)\(", usage_block)
