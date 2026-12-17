"""
vda5050:// keeps listening after the MQTT broker restarts, and a stop() that
comes in just as an order goes out still stops the AGV. No broker, no paho:
the MQTT client and the AGV are small stand-ins.
"""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from apyrobo.core import vda5050_adapter
from apyrobo.core.vda5050_adapter import Vda5050Adapter, Vda5050Error

BASE = "uagv/v2/test/AGV-1"
TOPICS = {f"{BASE}/state", f"{BASE}/factsheet", "uagv/+/test/AGV-1/connection"}


class FakePahoClient:
    """The part of paho's client the transport uses. Like a real broker with
    clean sessions, it forgets the subscriptions when the connection drops."""

    def __init__(self, **_kwargs: Any) -> None:
        self.subscribed: list[str] = []
        self.on_message: Any = None
        self.on_connect: Any = None

    def connect(self, host: str, port: int) -> None: ...

    def loop_start(self) -> None: ...

    def reconnect_delay_set(self, min_delay: int, max_delay: int) -> None: ...

    def subscribe(self, topic: str) -> None:
        self.subscribed.append(topic)

    def reconnect(self, *, accepted: bool = True) -> None:
        self.subscribed.clear()
        self.on_connect(self, None, None, SimpleNamespace(is_failure=not accepted), None)


@pytest.fixture
def paho(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = SimpleNamespace(
        Client=FakePahoClient,
        CallbackAPIVersion=SimpleNamespace(VERSION2=2),
    )
    monkeypatch.setattr(vda5050_adapter, "_paho", fake)
    monkeypatch.setattr(vda5050_adapter, "_HAS_PAHO", True)


def _connected() -> tuple[Vda5050Adapter, FakePahoClient]:
    adapter = Vda5050Adapter("AGV-1", manufacturer="test")
    adapter.connect()
    return adapter, adapter._transport._client


def test_every_reconnect_subscribes_again(paho: None):
    _, client = _connected()
    assert set(client.subscribed) == TOPICS
    for _ in range(2):
        client.reconnect()
        assert sorted(client.subscribed) == sorted(TOPICS)


def test_connecting_twice_does_not_double_the_subscriptions(paho: None):
    adapter, client = _connected()
    adapter.connect()
    client.reconnect()
    assert sorted(client.subscribed) == sorted(TOPICS)


def test_a_refused_reconnect_subscribes_to_nothing(paho: None):
    _, client = _connected()
    client.reconnect(accepted=False)
    assert client.subscribed == []


class Agv:
    """Transport and AGV in one. An order makes it drive, a cancelOrder makes
    it stop; it never arrives. ``before_order`` runs just before an order
    reaches it."""

    def __init__(self) -> None:
        self.on_message: Callable[[str, str], None] | None = None
        self.before_order: Callable[[], None] | None = None
        self.log: list[str] = []
        self.driving = False

    def connect(self, host: str, port: int) -> None: ...

    def disconnect(self) -> None: ...

    def subscribe(self, topic: str) -> None: ...

    def publish(self, topic: str, payload: str) -> None:
        msg = json.loads(payload)
        if topic.endswith("/order"):
            if self.before_order is not None:
                self.before_order()
            self.log.append("order")
            self.driving = True
            return
        for action in msg["actions"]:
            self.log.append(action["actionType"])
            if action["actionType"] == "cancelOrder":
                self.driving = False
            elif action["actionType"] == "stateRequest":
                assert self.on_message is not None
                self.on_message(f"{BASE}/state", json.dumps(
                    {"agvPosition": {"x": 0.0, "y": 0.0, "theta": 0.0}}
                ))


def _drive(agv: Agv) -> Vda5050Adapter:
    adapter = Vda5050Adapter(
        "AGV-1", transport=agv, manufacturer="test", order_timeout_sec=3.0,
    )
    adapter.connect()
    return adapter


def test_a_stop_just_before_the_order_goes_out_still_stops_the_agv():
    agv = Agv()
    adapter = _drive(agv)

    def stop_from_another_thread() -> None:
        thread = threading.Thread(target=adapter.stop)
        thread.start()
        thread.join(timeout=2.0)
        assert not thread.is_alive()

    agv.before_order = stop_from_another_thread
    began = time.monotonic()
    with pytest.raises(Vda5050Error, match=r"cancelled by stop\(\)"):
        adapter.move(5.0, 0.0)
    assert time.monotonic() - began < 2.0  # not the order timeout
    assert agv.log == ["stateRequest", "cancelOrder", "order", "cancelOrder"]
    assert not agv.driving


def test_a_stop_before_the_order_is_waited_for_is_not_forgotten():
    """The old order of steps: the stop landed, then move() cleared the event
    the stop had set, and waited out the whole order timeout."""
    agv = Agv()
    adapter = _drive(agv)
    done = adapter._order_done
    real_clear = done.clear
    stopper = threading.Thread(target=adapter.stop)

    def clear_while_stopping() -> None:
        stopper.start()
        stopper.join(timeout=0.3)  # gets no further while move() has the lock
        real_clear()

    done.clear = clear_while_stopping  # type: ignore[method-assign]
    began = time.monotonic()
    with pytest.raises(Vda5050Error, match=r"cancelled by stop\(\)"):
        adapter.move(5.0, 0.0)
    stopper.join(timeout=2.0)
    assert time.monotonic() - began < 2.0
    assert not agv.driving


def test_a_stop_during_the_drive_sends_one_cancel():
    agv = Agv()
    adapter = _drive(agv)
    timer = threading.Timer(0.2, adapter.stop)
    timer.start()
    with pytest.raises(Vda5050Error, match=r"cancelled by stop\(\)"):
        adapter.move(5.0, 0.0)
    timer.join()
    assert agv.log == ["stateRequest", "order", "cancelOrder"]
