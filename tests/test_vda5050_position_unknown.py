"""
vda5050:// before the AGV has said where it is: the position is unknown, not
(0, 0), so no zone check and no order may start from (0, 0). Driven against a
small in-process simulated AGV, no broker.
"""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest

from apyrobo.core.robot import Robot
from apyrobo.core.vda5050_adapter import Vda5050Adapter, Vda5050Error
from apyrobo.safety.enforcer import SafetyEnforcer, SafetyPolicy, SafetyViolation

BASE = "uagv/v2/test/AGV-1"
ZONE = {"x_min": 2.0, "x_max": 3.0, "y_min": 2.0, "y_max": 3.0}


class QuietAgv:
    """Transport and AGV in one. Sends no state until asked for one, and not
    even then when ``answers`` is False. Drives any order to its goal."""

    def __init__(self, position: tuple[float, float] = (0.0, 5.0)) -> None:
        self.on_message: Callable[[str, str], None] | None = None
        self.position = position
        self.answers = True
        self.initialized: bool | None = True
        self.fail_publish = False
        self.requests: list[dict[str, Any]] = []
        self.orders: list[dict[str, Any]] = []

    def connect(self, host: str, port: int) -> None: ...

    def disconnect(self) -> None: ...

    def subscribe(self, topic: str) -> None: ...

    def publish(self, topic: str, payload: str) -> None:
        if self.fail_publish:
            raise OSError("broker connection lost")
        msg = json.loads(payload)
        if topic.endswith("/order"):
            self.orders.append(msg)
            goal = msg["nodes"][-1]
            self.position = (goal["nodePosition"]["x"], goal["nodePosition"]["y"])
            self.send(orderId=msg["orderId"], lastNodeId=goal["nodeId"])
            return
        for action in msg["actions"]:
            if action["actionType"] == "stateRequest":
                self.requests.append(action)
                if self.answers:
                    self.send()

    def send(self, **over: Any) -> None:
        pos: dict[str, Any] = {
            "x": self.position[0], "y": self.position[1], "theta": 0.0, "mapId": "map",
        }
        if self.initialized is not None:
            pos["positionInitialized"] = self.initialized
        self.emit("state", {
            "orderId": "", "lastNodeId": "", "nodeStates": [], "edgeStates": [],
            "agvPosition": pos, "errors": [], **over,
        })

    def emit(self, subtopic: str, message: dict[str, Any]) -> None:
        assert self.on_message is not None
        self.on_message(f"{BASE}/{subtopic}", json.dumps(message))


def _adapter(agv: QuietAgv, **kwargs: Any) -> Vda5050Adapter:
    adapter = Vda5050Adapter(
        "AGV-1", transport=agv, manufacturer="test", order_timeout_sec=2.0,
        position_timeout_sec=kwargs.pop("position_timeout_sec", 0.1), **kwargs,
    )
    adapter.connect()
    return adapter


def _enforcer(agv: QuietAgv, **policy: Any) -> SafetyEnforcer:
    robot = Robot.discover(
        "vda5050://AGV-1", transport=agv, manufacturer="test",
        order_timeout_sec=5.0, position_timeout_sec=0.1,
    )
    robot.connect()
    return SafetyEnforcer(robot, policy=SafetyPolicy(collision_zones=[ZONE], **policy))


def test_connect_itself_sends_nothing():
    agv = QuietAgv()
    _adapter(agv)
    assert agv.requests == []


def test_connect_then_move_asks_for_the_position_and_starts_there():
    agv = QuietAgv()
    _adapter(agv).move(5.0, 5.0)
    assert len(agv.requests) == 1
    assert agv.requests[0]["blockingType"] == "NONE"
    start = agv.orders[0]["nodes"][0]["nodePosition"]
    assert (start["x"], start["y"]) == (0.0, 5.0)


def test_move_is_refused_while_the_position_is_unknown():
    agv = QuietAgv()
    agv.answers = False
    adapter = _adapter(agv)
    with pytest.raises(Vda5050Error, match="AGV-1 is unknown.*has not sent a state"):
        adapter.move(5.0, 0.0)
    assert agv.orders == []

    agv.send()  # its regular state comes in later
    adapter.move(5.0, 0.0)
    assert len(agv.orders) == 1


def test_get_position_raises_instead_of_saying_zero_zero():
    agv = QuietAgv()
    agv.answers = False
    adapter = _adapter(agv)
    with pytest.raises(Vda5050Error, match="unknown"):
        adapter.get_position()
    with pytest.raises(Vda5050Error, match="unknown"):
        _ = adapter.position


def test_state_without_a_position_leaves_it_unknown():
    agv = QuietAgv()
    agv.answers = False
    adapter = _adapter(agv)
    agv.emit("state", {"batteryState": {"batteryCharge": 50.0}})
    with pytest.raises(Vda5050Error, match="unknown"):
        adapter.get_position()


def test_a_quiet_agv_is_asked_and_waited_for_once_per_connection():
    agv = QuietAgv()
    agv.answers = False
    adapter = _adapter(agv, position_timeout_sec=0.3)
    began = time.monotonic()
    for _ in range(20):
        with pytest.raises(Vda5050Error):
            adapter.get_position()
    assert time.monotonic() - began < 3.0  # 20 waits would take 6 s
    assert len(agv.requests) == 1

    adapter.disconnect()
    adapter.connect()
    agv.answers = True
    assert adapter.get_position() == (0.0, 5.0)
    assert len(agv.requests) == 2


def test_an_answer_from_the_network_thread_ends_the_wait():
    agv = QuietAgv()
    agv.answers = False
    adapter = _adapter(agv, position_timeout_sec=30.0)
    timer = threading.Timer(0.1, agv.send)
    timer.start()
    began = time.monotonic()
    assert adapter.get_position() == (0.0, 5.0)
    assert time.monotonic() - began < 10.0
    timer.join()


def test_failed_state_request_is_a_readable_refusal():
    agv = QuietAgv()
    agv.fail_publish = True
    with pytest.raises(Vda5050Error, match="unknown"):
        _adapter(agv).move(1.0, 1.0)


def test_version_mismatch_found_while_waiting_is_the_reason_given():
    agv = QuietAgv()
    agv.answers = False
    adapter = _adapter(agv, position_timeout_sec=30.0)
    timer = threading.Timer(0.1, agv.emit, ("state", {"version": "3.0.0"}))
    timer.start()
    with pytest.raises(Vda5050Error, match=r"speaks VDA 5050 3\.0\.0"):
        adapter.move(1.0, 1.0)
    timer.join()


def test_agv_that_is_not_localized_is_refused_until_it_is():
    agv = QuietAgv()
    agv.initialized = False
    adapter = _adapter(agv)
    with pytest.raises(Vda5050Error, match="positionInitialized=false"):
        adapter.get_position()
    with pytest.raises(Vda5050Error, match="positionInitialized=false"):
        adapter.move(1.0, 1.0)
    assert agv.orders == []

    agv.initialized = True
    agv.send()
    assert adapter.get_position() == (0.0, 5.0)


def test_missing_position_initialized_counts_as_localized():
    agv = QuietAgv()
    agv.initialized = None
    assert _adapter(agv).get_position() == (0.0, 5.0)


def test_losing_localization_mid_order_keeps_the_drive_time_zone_check():
    """Raising mid-order would make every check skip, so the AGV would drive
    through the zone unseen."""
    agv = QuietAgv(position=(0.0, 0.0))
    enforcer = _enforcer(agv, check_zones_during_move=True, watchdog_interval=0.2)
    publish = agv.publish

    def stray(topic: str, payload: str) -> None:
        if not topic.endswith("/order"):
            publish(topic, payload)
            return
        agv.initialized = False
        agv.position = (2.5, 2.5)  # off its route, inside the zone
        agv.send(orderId=json.loads(payload)["orderId"], driving=True,
                 nodeStates=[{"nodeId": "goal"}])

    agv.publish = stray  # type: ignore[method-assign]
    with pytest.raises((SafetyViolation, Vda5050Error)):
        enforcer.move(5.0, 0.0)
    trip = enforcer.last_drive_time_trip
    assert trip is not None
    assert trip["type"] == "zone_entered_during_move"


def test_zone_check_starts_from_the_agv_not_from_zero_zero():
    agv = QuietAgv(position=(0.0, 5.0))
    enforcer = _enforcer(agv)
    with pytest.raises(SafetyViolation, match="crosses collision zone"):
        enforcer.move(5.0, 0.0)
    assert agv.orders == []


def test_zone_check_refuses_when_the_position_is_unknown():
    agv = QuietAgv()
    agv.answers = False
    enforcer = _enforcer(agv)
    with pytest.raises(SafetyViolation, match="position unavailable.*AGV-1 is unknown"):
        enforcer.move(5.0, 0.0)
    assert agv.orders == []


def test_stop_works_while_the_position_is_unknown():
    agv = QuietAgv()
    agv.answers = False
    _adapter(agv).stop()
    assert agv.requests == []


def test_position_before_connect_says_to_connect():
    agv = QuietAgv()
    adapter = Vda5050Adapter("AGV-1", transport=agv, manufacturer="test")
    with pytest.raises(Vda5050Error, match=r"not connected.*connect\(\) first"):
        adapter.get_position()
    assert agv.requests == []


def test_stop_while_move_waits_for_the_position_cancels_the_move():
    agv = QuietAgv()
    agv.answers = False
    adapter = _adapter(agv, position_timeout_sec=30.0)

    def stop_then_answer() -> None:
        adapter.stop()
        agv.send()

    timer = threading.Timer(0.1, stop_then_answer)
    timer.start()
    with pytest.raises(Vda5050Error, match=r"cancelled by stop\(\)"):
        adapter.move(5.0, 0.0)
    timer.join()
    assert agv.orders == []
    adapter.move(5.0, 0.0)  # the next move is not affected
    assert len(agv.orders) == 1
