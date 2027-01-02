"""mqtt:// and http:// are offline stubs: they must not pretend to reach a robot.

Neither adapter has a network client. Before this fix ``connect()`` reported
connected with no broker or server, ``move(2, 3)`` recorded (2, 3) and the
grippers returned True, so ``apyrobo connect http://192.0.2.1`` printed
"Connected" and ``apyrobo conformance`` called it conformant. Now both raise
``ConnectionError`` saying the adapter sends nothing, unless the caller asks
for the stub with ``offline=True``.
"""

from __future__ import annotations

import pytest

from apyrobo.core.adapters import HTTPAdapter, MQTTAdapter, get_adapter
from apyrobo.core.robot import Robot

ADAPTERS = [
    pytest.param(MQTTAdapter, "mqtt", id="mqtt"),
    pytest.param(HTTPAdapter, "http", id="http"),
]

COMMANDS = [
    ("move", (2.0, 3.0)),
    ("rotate", (1.0,)),
    ("stop", ()),
    ("cancel", ()),
    ("gripper_open", ()),
    ("gripper_close", ()),
]


@pytest.mark.parametrize("cls, scheme", ADAPTERS)
def test_connect_raises_and_stays_disconnected(cls, scheme):
    adapter = cls(robot_name="bot")
    with pytest.raises(ConnectionError) as exc:
        adapter.connect()
    message = str(exc.value)
    assert f"{scheme}://bot" in message
    assert "sends nothing" in message
    assert "offline=True" in message
    assert adapter.is_connected is False


@pytest.mark.parametrize("cls, scheme", ADAPTERS)
@pytest.mark.parametrize("name, args", COMMANDS)
def test_commands_raise_and_change_nothing(cls, scheme, name, args):
    adapter = cls(robot_name="bot")
    with pytest.raises(ConnectionError, match="sends nothing"):
        getattr(adapter, name)(*args)
    assert adapter.get_position() == (0.0, 0.0)
    assert adapter.get_orientation() == 0.0
    log = adapter.cmd_buffer if scheme == "mqtt" else adapter.request_log
    assert log == []


@pytest.mark.parametrize("scheme", ["mqtt", "http"])
def test_robot_move_through_discover_raises(scheme):
    robot = Robot.discover(f"{scheme}://192.0.2.1")
    with pytest.raises(ConnectionError, match="offline stub"):
        robot.move(2.0, 3.0)
    assert robot.get_position() == (0.0, 0.0)


def test_http_adapter_no_longer_starts_connected():
    assert HTTPAdapter(robot_name="bot").is_connected is False
    assert HTTPAdapter(robot_name="bot", offline=True).is_connected is True


@pytest.mark.parametrize("cls, scheme", ADAPTERS)
def test_offline_true_keeps_the_stub_for_tests(cls, scheme):
    adapter = get_adapter(scheme, "bot", offline=True)
    assert isinstance(adapter, cls)
    adapter.connect()
    assert adapter.is_connected is True
    adapter.move(2.0, 3.0)
    assert adapter.get_position() == (2.0, 3.0)
    assert adapter.gripper_close() is True
    log = adapter.cmd_buffer if scheme == "mqtt" else adapter.request_log
    assert len(log) == 2


def test_cli_connect_http_is_not_reported_connected(capsys, monkeypatch):
    from apyrobo.cli import main

    monkeypatch.setattr("sys.argv", ["apyrobo", "connect", "http://192.0.2.1"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code != 0
    out = capsys.readouterr()
    text = out.out + out.err
    assert "sends nothing" in text
    assert "Connected to" not in text
