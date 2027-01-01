"""unitree:// says so when a stop or a body command did not go out.

stop() with no SportClient (never connected, or after disconnect) used to log
'stopped' and return, and a StopMove() that raised was swallowed with a
warning, so Robot.stop(), the MCP stop tool and the enforcer's escalation all
believed the robot had been stopped. stand, sit_down, wave_hand and the H1
grippers returned True with nothing sent. Now stop() raises ConnectionError in
both cases, and the others return False without a connection.
"""

from __future__ import annotations

import pytest

from apyrobo.core import unitree_adapter
from apyrobo.core.robot import Robot
from apyrobo.core.unitree_adapter import UnitreeAdapter


class FakeSportClient:
    def __init__(self, fail_stop: bool = False) -> None:
        self.calls: list[str] = []
        self.fail_stop = fail_stop

    def StopMove(self) -> None:  # noqa: N802 - SDK name
        self.calls.append("StopMove")
        if self.fail_stop:
            raise RuntimeError("DDS write timed out")

    def StandUp(self) -> None:  # noqa: N802 - SDK name
        self.calls.append("StandUp")

    def StandDown(self) -> None:  # noqa: N802 - SDK name
        self.calls.append("StandDown")

    def Hello(self) -> None:  # noqa: N802 - SDK name
        self.calls.append("Hello")

    def HandAction(self, action: str) -> None:  # noqa: N802 - SDK name
        self.calls.append(f"HandAction({action})")


@pytest.fixture(autouse=True)
def sdk_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(unitree_adapter, "_UNITREE_SDK_AVAILABLE", True)


def test_stop_without_a_connection_raises():
    adapter = UnitreeAdapter("go2@192.168.1.10")
    with pytest.raises(ConnectionError, match="stop was not sent") as exc_info:
        adapter.stop()
    assert "emergency stop" in str(exc_info.value)


def test_stop_after_disconnect_raises():
    adapter = UnitreeAdapter("go2@192.168.1.10")
    client = FakeSportClient()
    adapter._sport_client = client  # what a successful connect() leaves behind
    adapter.disconnect()
    assert client.calls == ["StopMove"]
    with pytest.raises(ConnectionError, match="not connected"):
        adapter.stop()


def test_a_failed_stop_move_raises_and_keeps_the_cause():
    adapter = UnitreeAdapter("go2@192.168.1.10")
    adapter._sport_client = FakeSportClient(fail_stop=True)
    with pytest.raises(ConnectionError, match="may still be moving") as exc_info:
        adapter.stop()
    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert "DDS write timed out" in str(exc_info.value)


def test_a_connected_stop_still_sends_stop_move():
    adapter = UnitreeAdapter("go2@192.168.1.10")
    client = FakeSportClient()
    adapter._sport_client = client
    adapter.stop()
    assert client.calls == ["StopMove"]


def test_robot_stop_passes_the_failure_on():
    robot = Robot("go2", adapter=UnitreeAdapter("go2@192.168.1.10"))
    with pytest.raises(ConnectionError, match="stop was not sent"):
        robot.stop()


@pytest.mark.parametrize("action", ["stand", "sit_down", "wave_hand"])
def test_body_commands_without_a_connection_are_not_true(action):
    adapter = UnitreeAdapter("go2@192.168.1.10")
    standing_before = adapter.is_standing
    assert getattr(adapter, action)() is False
    assert adapter.is_standing == standing_before


@pytest.mark.parametrize("action", ["gripper_open", "gripper_close"])
def test_h1_grippers_without_a_connection_are_not_true(action):
    adapter = UnitreeAdapter("h1@10.0.0.5")
    assert getattr(adapter, action)() is False


@pytest.mark.parametrize(
    ("action", "call"),
    [
        ("stand", "StandUp"),
        ("sit_down", "StandDown"),
        ("wave_hand", "Hello"),
    ],
)
def test_body_commands_with_a_connection_still_work(action, call):
    adapter = UnitreeAdapter("go2@192.168.1.10")
    client = FakeSportClient()
    adapter._sport_client = client
    assert getattr(adapter, action)() is True
    assert client.calls == [call]
