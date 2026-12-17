"""apyrobo mcp connects an adapter that is not connected once it is created."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

import pytest

from apyrobo.core import adapters
from apyrobo.core.adapters import CapabilityAdapter
from apyrobo.core.schemas import AdapterState, RobotCapability
from apyrobo.core.vda5050_adapter import Vda5050Adapter
from apyrobo.mcp_server import build_server


class _Broker:
    """A transport with one AGV behind it that reaches every goal at once."""

    down = False

    def __init__(self) -> None:
        self.on_message: Any = None
        self.calls: list[tuple[str, int]] = []
        self.orders: list[dict[str, Any]] = []

    def connect(self, host: str, port: int) -> None:
        self.calls.append((host, port))
        if self.down:
            raise ConnectionRefusedError(111, "Connection refused")

    def disconnect(self) -> None:
        pass

    def subscribe(self, topic: str) -> None:
        if topic.endswith("/state"):
            self._state({"orderId": "", "lastNodeId": ""}, 0.0, 0.0)

    def publish(self, topic: str, payload: str) -> None:
        if not topic.endswith("/order"):
            return
        order = json.loads(payload)
        self.orders.append(order)
        goal = order["nodes"][1]
        self._state(
            {"orderId": order["orderId"], "lastNodeId": goal["nodeId"]},
            goal["nodePosition"]["x"], goal["nodePosition"]["y"],
        )

    def _state(self, order: dict[str, Any], x: float, y: float) -> None:
        self.on_message("uagv/v2/apyrobo/AGV-1/state", json.dumps({
            **order, "nodeStates": [], "edgeStates": [],
            "agvPosition": {"x": x, "y": y, "theta": 0.0, "mapId": "map"},
        }))


@pytest.fixture
def broker(monkeypatch: pytest.MonkeyPatch) -> _Broker:
    broker = _Broker()
    monkeypatch.setattr("apyrobo.core.vda5050_adapter._PahoTransport", lambda: broker)
    return broker


def _move(server: Any, x: float, y: float) -> dict[str, Any]:
    reply = server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "move_to", "arguments": {"x": x, "y": y}},
    })
    return reply["result"]


def test_vda5050_moves_through_the_server(broker: _Broker) -> None:
    server = build_server("vda5050://AGV-1", max_speed=0.5)
    assert broker.calls == [("localhost", 1883)]
    result = _move(server, 2.0, 1.0)
    assert not result.get("isError"), result
    assert json.loads(result["content"][0]["text"])["position"] == {"x": 2.0, "y": 1.0}
    assert broker.orders[0]["edges"][0]["maxSpeed"] == 0.5


def test_vda5050_move_into_a_zone_is_still_refused(broker: _Broker) -> None:
    zone = {"x_min": 2, "y_min": 2, "x_max": 4, "y_max": 4}
    server = build_server("vda5050://AGV-1", no_go_zones=[zone])
    assert _move(server, 3.0, 3.0)["isError"]
    assert broker.orders == []


def test_unreachable_broker_stops_the_start_and_names_it(broker: _Broker) -> None:
    broker.down = True
    with pytest.raises(ConnectionError) as info:
        build_server("vda5050://AGV-1")
    text = str(info.value)
    assert text.startswith("could not connect to vda5050://AGV-1 (broker localhost:1883): ")
    assert "Connection refused" in text


class _Adapter(CapabilityAdapter):
    """Counts connect() calls; `ready` is whether it starts out connected."""

    ready = False
    fails = False
    made: list[_Adapter] = []

    def __init__(self, robot_name: str, **kwargs: Any) -> None:
        super().__init__(robot_name, **kwargs)
        self.connects = 0
        if self.ready:
            self._state = AdapterState.CONNECTED
        self.made.append(self)

    def connect(self) -> None:
        self.connects += 1
        if self.fails:
            raise ValueError("no such port")
        super().connect()

    def get_capabilities(self) -> RobotCapability:
        return RobotCapability(robot_id=self.robot_name, name="t", capabilities=[])

    def move(self, x: float, y: float, speed: float | None = None) -> None:
        pass

    def stop(self) -> None:
        pass

    def get_health(self) -> dict[str, Any]:
        raise RuntimeError("no health before connect")


@pytest.mark.parametrize(("scheme", "ready", "connects"), [
    ("plugged", False, 1),
    ("plugged", True, 0),   # as mock://, mujoco:// and generated adapters start
    ("ros2", False, 0),     # works once created; connect() only adds a monitor
])
def test_connect_is_called_only_where_it_is_needed(
    monkeypatch: pytest.MonkeyPatch, scheme: str, ready: bool, connects: int,
) -> None:
    monkeypatch.setitem(adapters._ADAPTER_REGISTRY, scheme, _Adapter)
    monkeypatch.setattr(_Adapter, "ready", ready)
    monkeypatch.setattr(_Adapter, "made", [])
    build_server(f"{scheme}://r1")
    assert [a.connects for a in _Adapter.made] == [connects]


def test_a_failed_connect_is_readable_when_the_health_is_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(adapters._ADAPTER_REGISTRY, "plugged", _Adapter)
    monkeypatch.setattr(_Adapter, "fails", True)
    monkeypatch.setattr(_Adapter, "made", [])
    with pytest.raises(ConnectionError, match=r"^could not connect to plugged://r1: no such port$"):
        build_server("plugged://r1")


def test_cli_exits_with_one_line_when_the_robot_cannot_be_reached() -> None:
    code = (
        "import sys\n"
        "from apyrobo.core import vda5050_adapter as v\n"
        "class T:\n"
        "    def connect(self, host, port):\n"
        "        raise ConnectionRefusedError(111, 'Connection refused')\n"
        "v._PahoTransport = T\n"
        "from apyrobo.cli import main\n"
        "sys.argv = ['apyrobo', 'mcp', '--robot', 'vda5050://AGV-1']\n"
        "main()\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], input="", capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 1
    assert "Error: could not connect to vda5050://AGV-1 (broker localhost:1883)" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert proc.stdout == ""


def test_docs_name_the_broker_and_manufacturer_the_server_uses(broker: _Broker) -> None:
    from pathlib import Path

    server = build_server("vda5050://AGV-1")
    adapter = server.toolbox.robot._adapter
    assert isinstance(adapter, Vda5050Adapter)
    text = (Path(__file__).parents[1] / "docs" / "mcp.md").read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if line.startswith("| `--robot URI`"))
    assert f"`{adapter._broker}`" in row
    assert f"manufacturer is `{adapter._manufacturer}`" in row


def test_docs_row_names_every_uri_setting_and_its_example_parses() -> None:
    import re
    from pathlib import Path

    from apyrobo.core.vda5050_adapter import URI_KEYS, parse_robot_name

    text = (Path(__file__).parents[1] / "docs" / "mcp.md").read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if line.startswith("| `--robot URI`"))
    for key in URI_KEYS:
        assert f"`{key}`" in row
    example = re.search(r"'vda5050://([^']+)'", row)
    assert example is not None
    serial, settings = parse_robot_name(example[1])
    assert serial == "AGV-0042"
    assert settings == {"broker": "10.0.0.5:1883", "manufacturer": "mir"}
