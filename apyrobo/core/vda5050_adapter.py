"""
VDA5050 master-control adapter — drive any VDA5050-compliant AMR fleet.

`vda5050://` implements the **master-controller side** of VDA 5050 (the
MQTT interface standard the industrial-AMR world is converging on: MiR,
OTTO/Rockwell, Seegrid, BlueBotics). No ROS is required on the robot —
this is APYROBO's first non-ROS base.

    robot = Robot.discover(
        "vda5050://AGV-0042",
        broker="10.0.0.5:1883",
        manufacturer="mir",
    )
    robot.move(x=12.0, y=3.5)     # → publishes a VDA5050 Order
    robot.stop()                  # → instantAction cancelOrder

Where only a URI fits, such as `apyrobo mcp --robot`, it can carry the same
settings (quote it in a shell)::

    vda5050://AGV-0042?broker=10.0.0.5:1883&manufacturer=mir

It takes `broker`, `manufacturer` and `map_id`; a keyword argument wins over
the URI. Brokers that need a login or TLS are not supported.

Topic layout (VDA5050 §6.2), master side:

    {interface}/v{major}/{manufacturer}/{serial}/order           ← we publish
    {interface}/v{major}/{manufacturer}/{serial}/instantActions  ← we publish
    {interface}/v{major}/{manufacturer}/{serial}/state           → we consume
    {interface}/v{major}/{manufacturer}/{serial}/connection      → we consume
    {interface}/v{major}/{manufacturer}/{serial}/factsheet       → we consume

`move()` publishes a two-node order (current position → goal, one edge,
both released — VDA5050 §6.6's "first node must be trivially reachable")
and blocks until the state stream reports the goal node reached, an order
error, or `order_timeout_sec`. `stop()` publishes a HARD-blocking
`cancelOrder` instant action and never raises (safety contract §2).

Protocol version: the adapter implements VDA 5050 2.x. Constructing it
with another major (``protocol_version="3.0.0"``) raises `Vda5050Error`.
If the AGV announces itself on another major's topics, or its messages
carry another major in the ``version`` header, the mismatch is reported in
`get_health()`, any order in flight fails, and `move()` refuses with a
readable error instead of timing out. `connect()` clears it.

Position: unknown until the AGV sends a state with an ``agvPosition``, and
whenever it says ``positionInitialized`` is false. An AGV may stay quiet for
up to 30 s (VDA5050 2.0 §6.10), so the first time the position is needed the
adapter sends a `stateRequest` and waits up to `position_timeout_sec`. If
the position is still unknown, `get_position()` raises and `move()` refuses.

Transport: paho-mqtt (`pip install 'apyrobo[vda5050]'`) by default; any
object satisfying the small `Vda5050Transport` duck type can be injected
via the ``transport=`` kwarg — the test suite drives the full protocol
against an in-process simulated AGV this way, brokerless.

Verified today against that simulated AGV and the conformance suite —
**not yet against physical hardware** (that is the Arc-1 gate; see
ROADMAP.md).
"""
from __future__ import annotations

import contextlib
import json
import logging
import re
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any
from urllib.parse import unquote

from apyrobo.core.adapters import CapabilityAdapter, register_adapter
from apyrobo.core.schemas import (
    Capability,
    CapabilityType,
    RobotCapability,
)

logger = logging.getLogger(__name__)

try:  # optional dependency — tests inject a transport instead
    import paho.mqtt.client as _paho  # type: ignore
    _HAS_PAHO = True
except ImportError:  # pragma: no cover
    _paho = None
    _HAS_PAHO = False


class Vda5050Error(RuntimeError):
    """Raised on order rejection, transport failure, or timeout."""


#: Major versions of VDA 5050 this adapter implements. Orders, state
#: parsing and topic layout follow 2.x; other majors are refused up front
#: rather than silently talking past the AGV.
SUPPORTED_MAJOR_VERSIONS: frozenset[str] = frozenset({"2"})


DEFAULT_BROKER = "localhost:1883"
DEFAULT_MANUFACTURER = "apyrobo"

#: What a vda5050:// URI may set after the "?".
URI_KEYS = ("broker", "manufacturer", "map_id")

_BROKER_RE = re.compile(r"[^\s:/@?#]+(?::(\d{1,5}))?")


def parse_robot_name(name: str) -> tuple[str, dict[str, str]]:
    """Split ``SERIAL?broker=HOST:PORT&manufacturer=NAME`` into its parts.

    Raises ValueError for anything it cannot use. The messages never repeat a
    value, because it may be a password put there by mistake.
    """
    serial, _, query = name.partition("?")
    if "@" in serial:
        raise ValueError(
            "a vda5050:// URI takes no user name or password: brokers that "
            "need a login are not supported"
        )
    if not serial:
        raise ValueError(
            "a vda5050:// URI needs the AGV's serial number: "
            "vda5050://SERIAL?broker=HOST:PORT"
        )
    allowed = ", ".join(URI_KEYS)
    settings: dict[str, str] = {}
    for part in query.split("&") if query else ():
        raw_key, _, raw_value = part.partition("=")
        key, value = unquote(raw_key), unquote(raw_value)
        if key not in URI_KEYS:
            # A part without "=" may be a stray value, so it is not named.
            what = f"{key!r}" if "=" in part else "a part without '='"
            raise ValueError(f"a vda5050:// URI cannot set {what}; it takes {allowed}")
        if key in settings:
            raise ValueError(f"a vda5050:// URI sets {key} twice")
        if not value.strip():
            raise ValueError(f"a vda5050:// URI sets {key} to nothing")
        settings[key] = value
    if "broker" in settings:
        match = _BROKER_RE.fullmatch(settings["broker"])
        if not match or (match[1] and not 1 <= int(match[1]) <= 65535):
            raise ValueError(
                "broker in a vda5050:// URI must be HOST or HOST:PORT; a login, "
                "TLS and IPv6 addresses are not supported"
            )
    if re.search(r"[/+#\x00]", settings.get("manufacturer", "")):
        raise ValueError(
            "manufacturer in a vda5050:// URI cannot contain '/', '+' or '#': "
            "it is one level of the MQTT topic"
        )
    return serial, settings


def robot_key(name: str) -> str:
    """One string per AGV, however its URI is written (see robot_lock)."""
    serial, settings = parse_robot_name(name)
    host, _, port = settings.get("broker", DEFAULT_BROKER).partition(":")
    manufacturer = settings.get("manufacturer", DEFAULT_MANUFACTURER)
    return f"{host.lower()}:{int(port or 1883)}/{manufacturer}/{serial}"


def _major(version: str) -> str:
    return str(version).strip().lstrip("vV").split(".", 1)[0]


def _order_refs(error: dict[str, Any]) -> list[Any]:
    """orderId values an AGV error names in its errorReferences."""
    refs = error.get("errorReferences") or []
    if not isinstance(refs, list):
        return []
    return [
        r.get("referenceValue") for r in refs
        if isinstance(r, dict) and r.get("referenceKey") == "orderId"
    ]


# ---------------------------------------------------------------------------
# Transport — paho by default, injectable for tests
# ---------------------------------------------------------------------------

class _PahoTransport:
    """Thin wrapper mapping the adapter's needs onto paho-mqtt 2.x."""

    def __init__(self) -> None:
        if not _HAS_PAHO:
            raise ImportError(
                "paho-mqtt is required for vda5050:// — install with: "
                "pip install 'apyrobo[vda5050]'"
            )
        self.on_message: Callable[[str, str], None] | None = None
        #: Runs each time the broker has accepted a connection.
        self.on_connected: Callable[[], None] | None = None
        #: False once the broker is gone, until paho has reconnected by itself.
        self.connected = True
        self._client = _paho.Client(
            callback_api_version=_paho.CallbackAPIVersion.VERSION2,
            client_id=f"apyrobo-master-{uuid.uuid4().hex[:8]}",
        )
        self._client.on_message = self._dispatch
        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect
        # paho waits up to 120 s between tries by default; a stop may be waiting.
        self._client.reconnect_delay_set(min_delay=1, max_delay=5)
        self._topics: list[str] = []

    def _on_connect(
        self, client: Any, _userdata: Any, _flags: Any, reason_code: Any,
        _properties: Any,
    ) -> None:
        """paho reconnects by itself after a broker restart or a network drop,
        but the broker has forgotten the subscriptions by then."""
        if reason_code.is_failure:
            return
        for topic in list(self._topics):
            client.subscribe(topic)
        self.connected = True
        if self.on_connected is not None:
            self.on_connected()

    def _on_disconnect(
        self, _client: Any, _userdata: Any, _flags: Any, reason_code: Any,
        _properties: Any,
    ) -> None:
        self.connected = False
        logger.warning("Vda5050Adapter: MQTT connection ended: %s", reason_code)

    def _dispatch(self, _client: Any, _userdata: Any, msg: Any) -> None:
        if self.on_message is not None:
            self.on_message(msg.topic, msg.payload.decode("utf-8", "replace"))

    def connect(self, host: str, port: int) -> None:
        self.connected = True
        self._client.connect(host, port)
        self._client.loop_start()

    def disconnect(self) -> None:
        self._client.loop_stop()
        self._client.disconnect()

    def subscribe(self, topic: str) -> None:
        if topic not in self._topics:
            self._topics.append(topic)
        self._client.subscribe(topic)

    def publish(self, topic: str, payload: str) -> None:
        info = self._client.publish(topic, payload, qos=0)
        if info.rc != 0:  # paho drops a QoS 0 message it cannot send
            raise ConnectionError(f"MQTT publish failed (paho code {int(info.rc)})")


# ---------------------------------------------------------------------------
# The adapter
# ---------------------------------------------------------------------------

@register_adapter("vda5050")
class Vda5050Adapter(CapabilityAdapter):
    """Master-control adapter for a single VDA5050 AGV (see module docs)."""

    ORDER_TIMEOUT_SEC = 120.0
    POSITION_TIMEOUT_SEC = 3.0

    def __init__(self, robot_name: str, **kwargs: Any) -> None:
        robot_name, from_uri = parse_robot_name(robot_name)
        kwargs = {**from_uri, **kwargs}
        super().__init__(robot_name, **kwargs)
        self._broker: str = kwargs.get("broker", DEFAULT_BROKER)
        self._manufacturer: str = kwargs.get("manufacturer", DEFAULT_MANUFACTURER)
        self._interface: str = kwargs.get("interface_name", "uagv")
        self._version: str = kwargs.get("protocol_version", "2.0.0")
        self._map_id: str = kwargs.get("map_id", "map")
        self._order_timeout_sec: float = float(
            kwargs.get("order_timeout_sec", self.ORDER_TIMEOUT_SEC)
        )
        self._position_timeout_sec: float = float(
            kwargs.get("position_timeout_sec", self.POSITION_TIMEOUT_SEC)
        )
        major = _major(self._version)
        if major not in SUPPORTED_MAJOR_VERSIONS:
            raise Vda5050Error(
                f"vda5050:// implements VDA 5050 2.x; protocol_version="
                f"{self._version!r} is not supported yet. Configure the AGV "
                "(or its gateway) for VDA 5050 2.x and pass "
                "protocol_version='2.0.0'."
            )
        self._transport = kwargs.get("transport") or _PahoTransport()

        self._base_topic = (
            f"{self._interface}/v{major}/{self._manufacturer}/{robot_name}"
        )

        self._lock = threading.Lock()
        self._header_id = 0
        # None until the AGV reports one; see _known_position().
        self._position: tuple[float, float] | None = None
        self._position_initialized = True
        # Set once there is nothing more to wait for: a position came in, or
        # the AGV turned out to speak another major.
        self._position_answered = threading.Event()
        self._position_wait_until: float | None = None
        self._orientation = 0.0
        self._battery_pct: float | None = None
        self._agv_errors: list[dict[str, Any]] = []
        self._agv_online: bool | None = None
        self._factsheet: dict[str, Any] = {}
        self._driving = False
        # Set when the AGV speaks a different VDA 5050 major than we do.
        self._agv_version: str | None = None
        self._version_mismatch: str | None = None

        # Active-order tracking for blocking move()
        self._active_order_id: str | None = None
        self._goal_node_id: str | None = None
        self._order_done = threading.Event()
        self._order_error: str | None = None
        self._order_stopped = False
        self._stops = 0  # stop() calls so far, see move()
        # True while a cancelOrder could not be sent; see _cancel_order().
        self._cancel_owed = False
        # True once that one is sent, until the AGV is heard again: it may come
        # back to the broker later than we do and miss it.
        self._cancel_unheard = False
        # Reentrant: a transport may hand us the AGV's answer inside publish().
        self._cancel_lock = threading.RLock()

        logger.info(
            "Vda5050Adapter created for %s (broker=%s, topic=%s)",
            robot_name, self._broker, self._base_topic,
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def connect(self) -> None:
        host, _, port = self._broker.partition(":")
        with self._lock:
            self._agv_version = None
            self._version_mismatch = None
            self._position_wait_until = None
            if self._position is None:
                self._position_answered.clear()
        self._transport.on_message = self._on_message
        self._transport.on_connected = self._send_owed_cancel
        self._transport.connect(host or "localhost", int(port or 1883))
        for sub in ("state", "factsheet"):
            self._transport.subscribe(f"{self._base_topic}/{sub}")
        # Connection is watched across all majors ("+" wildcard) so an AGV
        # announcing itself on e.g. uagv/v3/... is reported instead of the
        # master silently waiting on v2 topics nobody publishes to.
        self._transport.subscribe(
            f"{self._interface}/+/{self._manufacturer}/{self.robot_name}/connection"
        )
        super().connect()
        logger.info("Vda5050Adapter: connected to %s", self._broker)

    def disconnect(self) -> None:
        with contextlib.suppress(Exception):
            self._transport.disconnect()
        super().disconnect()

    # ------------------------------------------------------------------
    # Inbound: state / connection / factsheet
    # ------------------------------------------------------------------

    def _on_message(self, topic: str, payload: str) -> None:
        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            logger.warning("Vda5050Adapter: non-JSON on %s", topic)
            return
        if not isinstance(data, dict):
            return
        if self._check_version(topic, data):
            return
        suffix = topic.rsplit("/", 1)[-1]
        if suffix == "state":
            self._send_owed_cancel(agv_listens=True)
            self._handle_state(data)
        elif suffix == "connection":
            self._agv_online = data.get("connectionState") == "ONLINE"
        elif suffix == "factsheet":
            self._factsheet = data

    def _check_version(self, topic: str, data: dict[str, Any]) -> bool:
        """Detect an AGV speaking another VDA 5050 major.

        Looks at the major in the topic (``{interface}/v{major}/...``) and
        at the message header's ``version`` field. On a mismatch, records
        it, fails any order in flight with a readable error, and returns
        True so the message is not parsed with the wrong schema.
        """
        ours = _major(self._version)
        topic_major: str | None = None
        prefix = f"{self._interface}/"
        if topic.startswith(prefix):
            seg = topic[len(prefix):].split("/", 1)[0]
            if seg[:1] in ("v", "V"):
                topic_major = _major(seg)
        header_version = data.get("version")
        theirs: str | None = None
        if topic_major is not None and topic_major != ours:
            theirs = str(header_version) if header_version else f"{topic_major}.x"
        elif isinstance(header_version, str) and _major(header_version) != ours:
            theirs = header_version
        if theirs is None:
            return False

        message = (
            f"AGV {self.robot_name} speaks VDA 5050 {theirs} (on {topic}); "
            f"this adapter speaks {self._version}. Configure the AGV for "
            "VDA 5050 2.x; other majors are not supported yet."
        )
        with self._lock:
            first = self._version_mismatch is None
            self._agv_version = theirs
            self._version_mismatch = message
            if self._active_order_id is not None:
                self._order_error = message
                self._order_done.set()
        self._position_answered.set()
        if first:
            logger.error("Vda5050Adapter: %s", message)
        return True

    def _handle_state(self, s: dict[str, Any]) -> None:
        with self._lock:
            pos = s.get("agvPosition") or {}
            if isinstance(pos, dict) and "x" in pos and "y" in pos:
                self._position = (float(pos["x"]), float(pos["y"]))
                self._orientation = float(pos.get("theta", self._orientation))
                self._position_initialized = pos.get("positionInitialized") is not False
                self._position_answered.set()
            batt = s.get("batteryState") or {}
            if isinstance(batt, dict) and "batteryCharge" in batt:
                self._battery_pct = float(batt["batteryCharge"])
            errors = s.get("errors") or []
            self._agv_errors = errors if isinstance(errors, list) else []
            self._driving = bool(s.get("driving", False))

            if not self._active_order_id:
                return
            ours = self._active_order_id
            # An error that names our order fails it even when the state still
            # carries another orderId: that is how an AGV rejects an order it
            # never accepted (e.g. a validationError or orderError). Any FATAL
            # error fails it too, whatever orderId the state carries, because
            # an AGV in a FATAL state cannot drive. Before, both cases waited
            # for the state to carry our orderId, so move() sat out the full
            # order timeout.
            order_refs = [
                e for e in self._agv_errors
                if isinstance(e, dict) and ours in _order_refs(e)
            ]
            fatal = [
                e for e in self._agv_errors
                if isinstance(e, dict) and e.get("errorLevel") == "FATAL"
            ]
            if order_refs or fatal:
                err = (order_refs or fatal)[0]
                self._order_error = str(
                    err.get("errorType") or err.get("errorDescription") or "AGV error"
                )
                self._order_done.set()
                return

            # Order progress (VDA5050 §6.10): done when the state references
            # our order, the node/edge horizons are empty, and lastNodeId is
            # the goal.
            if (
                s.get("orderId") == ours
                and not s.get("nodeStates")
                and not s.get("edgeStates")
                and s.get("lastNodeId") == self._goal_node_id
            ):
                self._order_error = None
                self._order_done.set()

    # ------------------------------------------------------------------
    # Outbound: order / instantActions
    # ------------------------------------------------------------------

    def _header(self) -> dict[str, Any]:
        with self._lock:
            self._header_id += 1
            hid = self._header_id
        return {
            "headerId": hid,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime()),
            "version": self._version,
            "manufacturer": self._manufacturer,
            "serialNumber": self.robot_name,
        }

    @property
    def _broker_connected(self) -> bool:
        # An injected transport may not report its connection.
        return self.is_connected and bool(getattr(self._transport, "connected", True))

    def _no_broker(self, x: float, y: float) -> Vda5050Error:
        return Vda5050Error(
            f"move to ({x}, {y}) was not sent: the connection to the MQTT broker "
            f"{self._broker} is lost. It reconnects by itself; check the broker "
            "and the network, then try again"
        )

    def _publish(self, subtopic: str, message: dict[str, Any]) -> None:
        self._transport.publish(
            f"{self._base_topic}/{subtopic}", json.dumps(message)
        )

    def _build_order(
        self,
        start: tuple[float, float],
        x: float,
        y: float,
        speed: float | None,
    ) -> dict[str, Any]:
        order_id = f"apyrobo-{uuid.uuid4().hex[:12]}"
        start_id, goal_id = f"{order_id}-n0", f"{order_id}-n1"
        sx, sy = start
        edge: dict[str, Any] = {
            "edgeId": f"{order_id}-e0",
            "sequenceId": 1,
            "released": True,
            "startNodeId": start_id,
            "endNodeId": goal_id,
            "actions": [],
        }
        if speed is not None:
            edge["maxSpeed"] = float(speed)
        return {
            **self._header(),
            "orderId": order_id,
            "orderUpdateId": 0,
            "nodes": [
                {
                    "nodeId": start_id,
                    "sequenceId": 0,
                    "released": True,
                    "nodePosition": {"x": sx, "y": sy, "mapId": self._map_id},
                    "actions": [],
                },
                {
                    "nodeId": goal_id,
                    "sequenceId": 2,
                    "released": True,
                    "nodePosition": {"x": float(x), "y": float(y), "mapId": self._map_id},
                    "actions": [],
                },
            ],
            "edges": [edge],
        }

    # ------------------------------------------------------------------
    # Position
    # ------------------------------------------------------------------

    def _request_state(self) -> None:
        """Ask the AGV for a state now instead of at its next interval."""
        self._publish("instantActions", {
            **self._header(),
            "actions": [
                {
                    "actionType": "stateRequest",
                    "actionId": f"apyrobo-state-{uuid.uuid4().hex[:8]}",
                    "blockingType": "NONE",
                }
            ],
        })

    def _known_position(self) -> tuple[float, float]:
        """The last position the AGV reported, or Vda5050Error if unknown.

        Asks for a state and waits once per connection, not on every call,
        so that polling an AGV that stays quiet does not block each time.
        """
        if self._position is None and self.is_connected:
            with self._lock:
                ask = self._position_wait_until is None
                if ask:
                    self._position_wait_until = (
                        time.monotonic() + self._position_timeout_sec
                    )
                until = self._position_wait_until or 0.0
            if ask:
                try:
                    self._request_state()
                except Exception as exc:
                    logger.warning("Vda5050Adapter: stateRequest failed: %s", exc)
            self._position_answered.wait(max(0.0, until - time.monotonic()))

        with self._lock:
            position = self._position
            # While an order runs, the drive-time checks need the coordinates
            # the AGV goes on sending, even if it stops vouching for them:
            # without any they would be skipped and the AGV would drive on.
            trusted = self._position_initialized or self._active_order_id is not None
            mismatch = self._version_mismatch
        if position is None and not self.is_connected:
            raise Vda5050Error(
                f"the position of AGV {self.robot_name} is unknown: "
                "vda5050:// is not connected — call connect() first"
            )
        if position is None:
            raise Vda5050Error(mismatch or (
                f"the position of AGV {self.robot_name} is unknown: it has not "
                "sent a state with an agvPosition yet. Check that it is online "
                "and localized, then try again (an AGV may send its state only "
                "every 30 s)"
            ))
        if not trusted:
            raise Vda5050Error(
                f"the position of AGV {self.robot_name} is unknown: it reports "
                "positionInitialized=false. Localize it, then try again"
            )
        return position

    # ------------------------------------------------------------------
    # CapabilityAdapter interface
    # ------------------------------------------------------------------

    def move(self, x: float, y: float, speed: float | None = None) -> None:
        if not self.is_connected:
            raise Vda5050Error(
                "vda5050:// is not connected — call connect() first "
                "(commands are never queued for replay; wire-safety §4)"
            )
        if self._version_mismatch is not None:
            raise Vda5050Error(self._version_mismatch)
        if not self._broker_connected:
            raise self._no_broker(x, y)
        stops_before = self._stops
        order = self._build_order(self._known_position(), x, y, speed)
        with self._lock:
            if self._stops != stops_before:
                # stop() came while we waited for the position. It had no
                # order to cancel, so sending ours now would undo the stop.
                raise Vda5050Error(
                    f"move to ({x}, {y}) was cancelled by stop() before its "
                    "order was sent"
                )
            self._active_order_id = order["orderId"]
            self._goal_node_id = order["nodes"][1]["nodeId"]
            self._order_error = None
            self._order_stopped = False
            # Cleared under the lock: a stop() from here on sets it again.
            self._order_done.clear()
        # A stop the AGV has not heard yet goes first: after the order, it would
        # cancel this move instead of the old one.
        self._send_owed_cancel(agv_listens=True)
        try:
            if self._cancel_owed:
                raise ConnectionError("an earlier stop could not be sent")
            self._publish("order", order)
        except ConnectionError as exc:
            with self._lock:
                self._active_order_id = None
                self._goal_node_id = None
            raise self._no_broker(x, y) from exc
        if self._order_stopped:
            # stop() came in between, so its cancelOrder may have reached the
            # AGV before the order did. Cancel again, now that it is out.
            self._cancel_order()
        logger.info(
            "Vda5050Adapter: order %s → (%.2f, %.2f)", order["orderId"], x, y
        )

        if not self._order_done.wait(timeout=self._order_timeout_sec):
            self.stop()
            raise Vda5050Error(
                f"order {order['orderId']} timed out after "
                f"{self._order_timeout_sec:.0f}s (goal ({x}, {y}))"
            )
        if self._order_stopped and self._cancel_owed:
            raise Vda5050Error(
                f"stop() ended the wait for order {order['orderId']}, but the MQTT "
                f"broker {self._broker} is away and the stop was not sent: AGV "
                f"{self.robot_name} may still be driving to ({x}, {y})"
            )
        if self._order_stopped:
            raise Vda5050Error(
                f"order {order['orderId']} was cancelled by stop() before the "
                f"AGV reached the goal ({x}, {y})"
            )
        if self._order_error is not None:
            raise Vda5050Error(
                f"order {order['orderId']} failed on the AGV: {self._order_error}"
            )

    def _publish_cancel(self) -> None:
        action = {
            **self._header(),
            "actions": [
                {
                    "actionType": "cancelOrder",
                    "actionId": f"apyrobo-cancel-{uuid.uuid4().hex[:8]}",
                    "blockingType": "HARD",
                }
            ],
        }
        self._publish("instantActions", action)

    def _cancel_order(self) -> None:
        """Send a cancelOrder now, or as soon as the broker is back."""
        with self._cancel_lock:
            unheard = self._cancel_unheard
            error = self._try_cancel()
            self._cancel_unheard = unheard
        if error is not None:
            logger.error(
                "Vda5050Adapter: the stop did not reach AGV %s, which may go on "
                "driving: %s. It is sent as soon as the MQTT broker %s is back",
                self.robot_name, error, self._broker,
            )

    def _send_owed_cancel(self, agv_listens: bool = False) -> None:
        """Send the stop that could not go out while the broker was away: when
        the broker is back, and again when the AGV is."""
        with self._cancel_lock:
            if not (self._cancel_owed or self._cancel_unheard):
                return
            error = self._try_cancel()
            if error is None:
                self._cancel_unheard = not agv_listens
        if error is None:
            logger.warning(
                "Vda5050Adapter: the stop that could not be sent to AGV %s "
                "earlier is now sent", self.robot_name,
            )

    def _try_cancel(self) -> Exception | None:
        """Call with _cancel_lock held, so each stop goes out once."""
        self._cancel_owed = self._cancel_unheard = False
        try:
            if not getattr(self._transport, "connected", True):
                raise ConnectionError("no connection to the MQTT broker")
            self._publish_cancel()
        except Exception as exc:
            self._cancel_owed = True
            return exc
        return None

    def stop(self) -> None:
        """Publish cancelOrder. Never raises — safety contract (§2).

        While the MQTT broker is away nothing can reach the AGV: the stop is
        then logged as an error and sent once the connection is back.
        """
        self._cancel_order()
        with self._lock:
            self._stops += 1
            if self._active_order_id is not None and not self._order_done.is_set():
                # A move() blocked on this order must not report success.
                self._order_stopped = True
            self._active_order_id = None
            self._goal_node_id = None
        self._order_done.set()

    def cancel(self) -> None:
        self.stop()

    def get_capabilities(self) -> RobotCapability:
        agv_class = str(self._factsheet.get("typeSpecification", {}).get(
            "agvClass", "CARRIER"
        )) if isinstance(self._factsheet.get("typeSpecification"), dict) else "CARRIER"
        max_speed = 1.0
        phys = self._factsheet.get("physicalParameters")
        if isinstance(phys, dict) and "speedMax" in phys:
            with contextlib.suppress(TypeError, ValueError):
                max_speed = float(phys["speedMax"])
        return RobotCapability(
            robot_id=self.robot_name,
            name=f"VDA5050-{self.robot_name}",
            capabilities=[
                Capability(
                    capability_type=CapabilityType.NAVIGATE,
                    name="navigate_to",
                    description="VDA5050 order to a target node",
                ),
            ],
            sensors=[],
            max_speed=max_speed,
            metadata={
                "transport": "vda5050",
                "broker": self._broker,
                "manufacturer": self._manufacturer,
                "agv_class": agv_class,
            },
        )

    def get_position(self) -> tuple[float, float]:
        """Last reported (x, y); raises Vda5050Error while it is unknown."""
        return self._known_position()

    def get_orientation(self) -> float:
        return self._orientation

    def get_health(self) -> dict[str, Any]:
        return {
            "state": self._state.value,
            "adapter": "Vda5050Adapter",
            "robot": self.robot_name,
            "broker": self._broker,
            "broker_connected": self._broker_connected,
            "stop_pending": self._cancel_owed or self._cancel_unheard,
            "agv_online": self._agv_online,
            "battery_pct": self._battery_pct,
            "driving": self._driving,
            "errors": len(self._agv_errors),
            "protocol_version": self._version,
            "agv_protocol_version": self._agv_version,
            "version_mismatch": self._version_mismatch,
        }

    @property
    def position(self) -> tuple[float, float]:
        return self._known_position()
