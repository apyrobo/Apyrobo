"""A vda5050:// URI can name the broker, the manufacturer and the map."""

from __future__ import annotations

import io
import json
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from apyrobo import mcp_clients
from apyrobo.core.robot import Robot
from apyrobo.core.vda5050_adapter import parse_robot_name
from apyrobo.mcp_clients import server_args
from apyrobo.mcp_server import build_server
from apyrobo.robot_lock import lock_path

URI = "vda5050://AGV-0042?broker=10.0.0.5:1884&manufacturer=mir&map_id=hall%202"


class _Broker:
    """A transport with one AGV behind it that reaches every goal at once."""

    def __init__(self) -> None:
        self.on_message: Any = None
        self.calls: list[tuple[str, int]] = []
        self.subscribed: list[str] = []
        self.published: list[tuple[str, dict[str, Any]]] = []

    def connect(self, host: str, port: int) -> None:
        self.calls.append((host, port))

    def disconnect(self) -> None:
        pass

    def subscribe(self, topic: str) -> None:
        self.subscribed.append(topic)
        if topic.endswith("/state"):
            self._state(topic, {"orderId": "", "lastNodeId": ""}, 0.0, 0.0)

    def publish(self, topic: str, payload: str) -> None:
        message = json.loads(payload)
        self.published.append((topic, message))
        if topic.endswith("/order"):
            goal = message["nodes"][1]
            at = goal["nodePosition"]
            self._state(
                topic.replace("/order", "/state"),
                {"orderId": message["orderId"], "lastNodeId": goal["nodeId"]},
                at["x"], at["y"],
            )

    def _state(self, topic: str, order: dict[str, Any], x: float, y: float) -> None:
        self.on_message(topic, json.dumps({
            **order, "nodeStates": [], "edgeStates": [],
            "agvPosition": {"x": x, "y": y, "theta": 0.0, "mapId": "m"},
        }))


@pytest.fixture
def broker(monkeypatch: pytest.MonkeyPatch) -> _Broker:
    broker = _Broker()
    monkeypatch.setattr("apyrobo.core.vda5050_adapter._PahoTransport", lambda: broker)
    return broker


def test_the_server_drives_the_agv_the_uri_names(broker: _Broker) -> None:
    server = build_server(URI, max_speed=0.5)
    assert broker.calls == [("10.0.0.5", 1884)]
    assert "uagv/v2/mir/AGV-0042/state" in broker.subscribed
    reply = server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "move_to", "arguments": {"x": 2.0, "y": 1.0}},
    })
    assert not reply["result"].get("isError"), reply
    topic, order = broker.published[-1]
    assert topic == "uagv/v2/mir/AGV-0042/order"
    assert (order["manufacturer"], order["serialNumber"]) == ("mir", "AGV-0042")
    assert {n["nodePosition"]["mapId"] for n in order["nodes"]} == {"hall 2"}


def test_the_robot_id_is_the_serial_number(broker: _Broker) -> None:
    robot = Robot.discover(URI)
    assert robot.robot_id == "AGV-0042"
    assert robot.capabilities().robot_id == "AGV-0042"


def test_a_keyword_argument_wins_over_the_uri(broker: _Broker) -> None:
    Robot.discover(URI, broker="other:9").connect()
    assert broker.calls == [("other", 9)]
    assert "uagv/v2/mir/AGV-0042/state" in broker.subscribed


def test_without_settings_nothing_changes(broker: _Broker) -> None:
    Robot.discover("vda5050://AGV-1").connect()
    assert broker.calls == [("localhost", 1883)]
    assert "uagv/v2/apyrobo/AGV-1/state" in broker.subscribed


@pytest.mark.parametrize(("name", "reason"), [
    ("AGV-1?brokr=h", "'brokr'; it takes broker, manufacturer, map_id"),
    ("AGV-1?transport=x", "'transport'; it takes"),
    ("AGV-1?broker=h&broker=i", "broker twice"),
    ("AGV-1?broker=", "broker to nothing"),
    ("AGV-1?", None),
    ("AGV-1?broker=h&", "a part without '='"),
    ("AGV-1?broker=h:0", "HOST or HOST:PORT"),
    ("AGV-1?broker=h:70000", "HOST or HOST:PORT"),
    ("AGV-1?broker=h:port", "HOST or HOST:PORT"),
    ("AGV-1?broker=mqtts://h:8883", "TLS"),
    ("AGV-1?broker=[::1]:1883", "IPv6"),
    ("AGV-1?manufacturer=a/b", "one level of the MQTT topic"),
    ("AGV-1?manufacturer=%2B", "one level of the MQTT topic"),
    ("?broker=h", "serial number"),
])
def test_a_setting_it_cannot_use_is_refused(name: str, reason: str | None) -> None:
    if reason is None:
        assert parse_robot_name(name) == ("AGV-1", {})
        return
    with pytest.raises(ValueError) as info:
        parse_robot_name(name)
    assert reason in str(info.value)


@pytest.mark.parametrize("name", [
    "bob:hunter2@AGV-1",
    "AGV-1?broker=bob:hunter2@h:1883",
    "AGV-1?broker=h&password=hunter2",
    "AGV-1?broker=h&hunter2",
])
def test_a_login_is_refused_and_not_repeated(name: str) -> None:
    with pytest.raises(ValueError) as info:
        parse_robot_name(name)
    assert "hunter2" not in str(info.value)


def test_one_lock_per_agv_however_the_uri_is_written() -> None:
    plain = lock_path("vda5050://A")
    assert lock_path("vda5050://A?broker=LOCALHOST&manufacturer=apyrobo") == plain
    assert lock_path("vda5050://A?manufacturer=apyrobo&broker=localhost:1883") == plain
    assert lock_path("vda5050://A?map_id=hall") == plain
    others = ["vda5050://B", "vda5050://A?broker=h", "vda5050://A?broker=h:1884",
              "vda5050://A?manufacturer=mir"]
    assert len({plain, *map(lock_path, others)}) == 5


@pytest.mark.parametrize("remote", [False, True])
def test_mcp_config_refuses_what_the_server_would(remote: bool) -> None:
    with pytest.raises(ValueError, match="it takes broker, manufacturer, map_id"):
        server_args(robot="vda5050://AGV-1?user=bob", remote=remote)


def test_mcp_config_quotes_the_uri_for_the_shell() -> None:
    args = SimpleNamespace(
        client="claude-code", launcher="uvx", name="apyrobo", cfg_robot=URI,
        cfg_policy=None, cfg_policy_file=None, cfg_max_speed=None, cfg_no_go=None)
    out, err = io.StringIO(), io.StringIO()
    code = mcp_clients.main(args, stdout=out, stderr=err, which=lambda _n: sys.executable)
    assert code == 0, err.getvalue()
    command = out.getvalue().splitlines()[0]
    assert f"'{URI}'" in command
    assert URI in shlex.split(command)


def test_the_module_docs_show_a_uri_that_parses() -> None:
    from apyrobo.core import vda5050_adapter

    text = Path(vda5050_adapter.__file__).read_text(encoding="utf-8")
    line = next(x.strip() for x in text.splitlines() if x.strip().startswith("vda5050://AGV-0042?"))
    assert parse_robot_name(line.split("://", 1)[1]) == (
        "AGV-0042", {"broker": "10.0.0.5:1883", "manufacturer": "mir"})
