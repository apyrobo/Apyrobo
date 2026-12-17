"""
While the MQTT broker is away, vda5050:// refuses a move at once, says so in
get_health(), and sends a stop that could not go out once the broker is back.
No broker, no paho: the MQTT client is a small stand-in.
"""
from __future__ import annotations

import json
import logging
import time
from types import SimpleNamespace
from typing import Any

import pytest

from apyrobo.core import vda5050_adapter
from apyrobo.core.vda5050_adapter import Vda5050Adapter, Vda5050Error

BASE = "uagv/v2/test/AGV-1"
NO_CONNECTION = 4  # paho's MQTT_ERR_NO_CONN


class Client:
    """The part of paho's client the transport uses, with an AGV behind it.
    Like paho at QoS 0, it drops what is published without a connection."""

    def __init__(self, **_kwargs: Any) -> None:
        self.on_message: Any = None
        self.on_connect: Any = None
        self.on_disconnect: Any = None
        self.online = True
        self.max_delay = 120
        self.log: list[str] = []
        self.arrives = True
        self.before_order: Any = None

    def connect(self, host: str, port: int) -> None: ...

    def loop_start(self) -> None: ...

    def subscribe(self, topic: str) -> None: ...

    def reconnect_delay_set(self, min_delay: int, max_delay: int) -> None:
        self.max_delay = max_delay

    def lose_broker(self, *, noticed: bool = True) -> None:
        self.online = False
        if noticed:
            self.on_disconnect(self, None, None, "Unspecified error", None)

    def broker_back(self) -> None:
        self.online = True
        self.on_connect(self, None, None, SimpleNamespace(is_failure=False), None)

    def publish(self, topic: str, payload: str, qos: int) -> Any:
        msg = json.loads(payload)
        if topic.endswith("/order") and self.before_order is not None:
            self.before_order()
        if not self.online:
            return SimpleNamespace(rc=NO_CONNECTION)
        if topic.endswith("/order"):
            self.log.append("order")
            if self.arrives:
                self.state(orderId=msg["orderId"], lastNodeId=msg["nodes"][1]["nodeId"])
        else:
            self.log += [a["actionType"] for a in msg["actions"]]
        return SimpleNamespace(rc=0)

    def state(self, **fields: Any) -> None:
        payload = json.dumps({"agvPosition": {"x": 0.0, "y": 0.0}, **fields})
        self.on_message(self, None, SimpleNamespace(
            topic=f"{BASE}/state", payload=payload.encode()))


@pytest.fixture
def agv(monkeypatch: pytest.MonkeyPatch) -> tuple[Vda5050Adapter, Client]:
    monkeypatch.setattr(vda5050_adapter, "_paho", SimpleNamespace(
        Client=Client, CallbackAPIVersion=SimpleNamespace(VERSION2=2)))
    monkeypatch.setattr(vda5050_adapter, "_HAS_PAHO", True)
    adapter = Vda5050Adapter("AGV-1", manufacturer="test", order_timeout_sec=2.0)
    adapter.connect()
    client = adapter._transport._client
    client.state()
    return adapter, client


@pytest.mark.parametrize("noticed", [True, False])
def test_a_move_without_a_broker_is_refused_at_once(agv, noticed):
    adapter, client = agv
    client.lose_broker(noticed=noticed)
    began = time.monotonic()
    with pytest.raises(Vda5050Error, match="not sent: the connection to the MQTT broker"):
        adapter.move(5.0, 0.0)
    assert time.monotonic() - began < 1.0  # not the order timeout
    client.broker_back()
    assert client.log == []  # a refused move is not sent later
    adapter.move(5.0, 0.0)
    assert client.log == ["order"]


def test_health_says_the_broker_is_away(agv):
    adapter, client = agv
    assert adapter.get_health()["broker_connected"] is True
    client.lose_broker()
    assert adapter.get_health()["broker_connected"] is False
    client.broker_back()
    assert adapter.get_health()["broker_connected"] is True


@pytest.mark.parametrize("noticed", [True, False])
def test_a_stop_without_a_broker_is_sent_when_broker_and_agv_are_back(agv, noticed, caplog):
    adapter, client = agv
    client.lose_broker(noticed=noticed)
    with caplog.at_level(logging.ERROR):
        adapter.stop()
        adapter.stop()
    assert "may go on driving" in caplog.text
    assert adapter.get_health()["stop_pending"] is True
    client.broker_back()
    assert client.log == ["cancelOrder"]
    assert adapter.get_health()["stop_pending"] is True  # the AGV may be late
    client.state(driving=True)
    assert client.log == ["cancelOrder"] * 2
    assert adapter.get_health()["stop_pending"] is False
    client.state()
    client.lose_broker()
    client.broker_back()
    assert client.log == ["cancelOrder"] * 2


def test_the_late_stop_goes_out_before_the_next_order(agv):
    """The connection is back, but paho has not told us yet."""
    adapter, client = agv
    client.lose_broker(noticed=False)
    adapter.stop()
    client.online = True
    adapter.move(5.0, 0.0)
    client.broker_back()
    assert client.log == ["cancelOrder", "order"]


@pytest.mark.parametrize("heard_before", [True, False])
def test_an_agv_that_answers_at_once_gets_no_endless_stops(agv, heard_before):
    """The answer arrives on the same thread, while the stop is being sent."""
    adapter, client = agv
    real_publish = client.publish

    def publish_and_answer(topic: str, payload: str, qos: int) -> Any:
        info = real_publish(topic, payload, qos)
        if info.rc == 0:
            client.state()
        return info

    client.publish = publish_and_answer
    if heard_before:
        adapter.stop()
        assert client.log == ["cancelOrder"]
        return
    client.lose_broker()
    adapter.stop()
    client.broker_back()
    client.state()
    assert client.log == ["cancelOrder"] * 2


def test_the_repeated_stop_never_cancels_a_newer_order(agv):
    adapter, client = agv
    client.lose_broker()
    adapter.stop()
    client.broker_back()
    adapter.move(5.0, 0.0)
    client.state()
    assert client.log == ["cancelOrder", "cancelOrder", "order"]


def test_a_stopped_move_says_the_agv_may_still_drive(agv):
    adapter, client = agv
    client.arrives = False
    real_wait = adapter._order_done.wait

    def stop_without_a_broker(timeout: float) -> bool:
        client.lose_broker()
        adapter.stop()
        return real_wait(timeout)

    adapter._order_done.wait = stop_without_a_broker
    with pytest.raises(Vda5050Error, match="may still be driving"):
        adapter.move(5.0, 0.0)


def test_a_move_that_times_out_without_a_broker_is_cancelled_later(agv):
    adapter, client = agv
    client.arrives = False
    adapter._order_timeout_sec = 0.05
    real_wait = adapter._order_done.wait

    def lose_it_during_the_drive(timeout: float) -> bool:
        client.lose_broker()
        return real_wait(timeout)

    adapter._order_done.wait = lose_it_during_the_drive
    with pytest.raises(Vda5050Error, match="timed out"):
        adapter.move(5.0, 0.0)
    client.broker_back()
    assert client.log == ["order", "cancelOrder"]


def test_a_broker_lost_as_the_order_goes_out_fails_the_move(agv):
    adapter, client = agv
    client.before_order = lambda: client.lose_broker(noticed=False)
    with pytest.raises(Vda5050Error, match="was not sent"):
        adapter.move(5.0, 0.0)
    client.before_order = None
    client.broker_back()
    adapter.move(5.0, 0.0)
    assert client.log == ["order"]


def test_paho_tries_again_every_few_seconds(agv):
    assert agv[1].max_delay <= 5
