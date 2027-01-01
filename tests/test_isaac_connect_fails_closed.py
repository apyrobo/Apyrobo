"""isaac_sim:// no longer pretends when Isaac Sim is not there.

With no Isaac SDK and nothing answering the REST API, connect() used to log
"offline stub mode" and report connected; move() then recorded the target as
the position, grippers said True, and a REST move that got no answer was
ignored. The stub now needs an explicit offline=True. The host and port in
``isaac_sim://scene?host=…&port=…`` are read too: they were ignored.
"""

from __future__ import annotations

import socket

import pytest

import apyrobo.core.isaac_adapter  # noqa: F401  # registers isaac_sim://
from apyrobo.core.adapters import _ADAPTER_REGISTRY
from apyrobo.core.robot import Robot
from apyrobo.core.schemas import AdapterState


def _adapter_class():
    # Other tests reload the module, so use the class the scheme maps to now.
    return _ADAPTER_REGISTRY["isaac_sim"]


@pytest.fixture
def module_globals():
    return _adapter_class().connect.__globals__


@pytest.fixture
def no_sdk(monkeypatch, module_globals):
    monkeypatch.setitem(module_globals, "_OMNI_AVAILABLE", False)


@pytest.fixture
def closed_port():
    """A local port with nothing listening on it."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_connect_with_nothing_on_the_port_raises(no_sdk, closed_port):
    adapter = _adapter_class()("scene", host="127.0.0.1", port=closed_port)
    with pytest.raises(ConnectionError, match=f"127.0.0.1:{closed_port}/status"):
        adapter.connect()
    assert adapter.is_connected is False
    assert adapter.state == AdapterState.ERROR


def test_the_error_says_what_to_check(no_sdk, closed_port):
    adapter = _adapter_class()("scene", host="127.0.0.1", port=closed_port)
    with pytest.raises(ConnectionError) as err:
        adapter.connect()
    assert "REST API" in str(err.value)
    assert "offline=True" in str(err.value)


def test_robot_connect_raises_too(no_sdk, closed_port):
    robot = Robot.discover(f"isaac_sim://scene?host=127.0.0.1&port={closed_port}")
    with pytest.raises(ConnectionError):
        robot.connect()


def test_move_without_a_simulator_raises_and_records_nothing(no_sdk):
    adapter = _adapter_class()("scene")
    with pytest.raises(ConnectionError, match="not connected"):
        adapter.move(2.0, 3.0)
    assert adapter.position == (0.0, 0.0)
    assert adapter.is_moving is False


def test_rotate_without_a_simulator_raises(no_sdk):
    adapter = _adapter_class()("scene")
    with pytest.raises(ConnectionError):
        adapter.rotate(1.0)
    assert adapter._orientation == 0.0


def test_grippers_without_a_simulator_are_not_true(no_sdk):
    adapter = _adapter_class()("scene")
    assert adapter.gripper_open() is False
    assert adapter.gripper_close() is False


def test_a_rest_move_with_no_answer_raises(no_sdk, monkeypatch, module_globals):
    adapter = _adapter_class()("scene")
    adapter._rest_available = True
    monkeypatch.setitem(module_globals, "_isaac_rest_request", lambda *a, **k: None)
    with pytest.raises(ConnectionError, match="did not answer the move"):
        adapter.move(2.0, 3.0)
    assert adapter.position == (0.0, 0.0)


def test_a_rest_move_that_is_answered_still_moves(no_sdk, monkeypatch, module_globals):
    adapter = _adapter_class()("scene")
    adapter._rest_available = True
    monkeypatch.setitem(module_globals, "_isaac_rest_request", lambda *a, **k: {"ok": True})
    adapter.move(2.0, 3.0)
    assert adapter.position == (2.0, 3.0)


def test_offline_true_keeps_the_stub(no_sdk, closed_port):
    adapter = _adapter_class()("scene", host="127.0.0.1", port=closed_port, offline=True)
    adapter.connect()
    assert adapter.is_connected is True
    adapter.move(2.0, 3.0)
    assert adapter.position == (2.0, 3.0)
    assert adapter.gripper_open() is True


def test_uri_host_and_port_are_used():
    robot = Robot.discover("isaac_sim://warehouse?host=192.168.1.50&port=9000")
    adapter = robot._adapter
    assert adapter.robot_name == "warehouse"
    assert (adapter._host, adapter._port) == ("192.168.1.50", 9000)


def test_host_and_port_in_code_win_over_the_uri():
    adapter = _adapter_class()("warehouse?host=a&port=9000", host="b", port=1234)
    assert (adapter._host, adapter._port) == ("b", 1234)


@pytest.mark.parametrize(
    "name, words",
    [
        ("scene?bogus=1", "cannot set 'bogus'"),
        ("scene?port=0", "1 to 65535"),
        ("scene?port=http", "1 to 65535"),
        ("scene?host=", "to nothing"),
        ("scene?host=a&host=b", "twice"),
        ("?host=a", "needs a scene name"),
    ],
)
def test_a_bad_uri_is_refused(name, words):
    with pytest.raises(ValueError, match=words):
        Robot.discover(f"isaac_sim://{name}")


def test_creating_one_logs_the_address_it_will_use(caplog):
    # The "created" log line formatted the port passed in code, which is now
    # None by default, so creating the adapter raised once INFO was captured.
    import logging

    caplog.set_level(logging.INFO, logger="apyrobo.core.isaac_adapter")
    Robot.discover("isaac_sim://scene?host=10.0.0.5", offline=True)
    assert "host=10.0.0.5 port=8211" in caplog.text
