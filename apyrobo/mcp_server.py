"""MCP server: let an MCP client (Claude Desktop, Claude Code, Cursor, …)
drive a robot through APYROBO's safety enforcer.

Run it with ``apyrobo mcp``. The client talks to the server over stdio using
the Model Context Protocol (JSON-RPC 2.0, one message per line). Every motion
command goes through :class:`~apyrobo.safety.enforcer.SafetyEnforcer`, so the
model can ask for anything but the robot only does what the policy allows:
speeds above the limit are clamped, targets inside a no-go zone are refused,
and the refusal comes back as a tool error the model can read and act on.

The server needs no extra dependencies. It defaults to ``mock://turtlebot4``,
so it can be tried on a laptop with no ROS install.
"""

from __future__ import annotations

import contextlib
import difflib
import errno
import hashlib
import hmac
import importlib.util
import json
import logging
import math
import os
import queue
import re
import secrets
import select
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any

from apyrobo.__version__ import __version__
from apyrobo.place_names import NamedTask, known_places_text, place_key, resolve_places

logger = logging.getLogger(__name__)

# Legacy (``initialize`` handshake) versions, newest first. The server answers
# ``initialize`` with the client's requested version when it is one of these,
# otherwise with the newest.
SUPPORTED_PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

# Modern (stateless) versions: no handshake, every request carries its version
# and client capabilities in ``params._meta``. The server is dual-era: a
# request with that metadata is served statelessly, anything else as before.
MODERN_PROTOCOL_VERSIONS = ("2026-07-28",)

META_PROTOCOL_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CLIENT_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
META_SERVER_INFO = "io.modelcontextprotocol/serverInfo"

# How long a modern client may cache tools/list and server/discover. The
# tool set never changes while the server runs.
LIST_TTL_MS = 3_600_000

# JSON-RPC 2.0 error codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
# MCP error codes (2026-07-28)
UNSUPPORTED_PROTOCOL_VERSION = -32022

# --confirm-moves: tools that make the robot move ask the user first.
MOTION_TOOLS = ("move_to", "rotate", "execute_task")
CONFIRM_INPUT_KEY = "confirm_move"
# How long a confirmation request stays valid (seconds).
CONFIRM_TTL_S = 600
# End of the client's input stream (a JSON ``null`` line is a message).
_EOF = object()
# Tools that can make the robot move; refused once the client is gone.
MOTION_TOOLS = frozenset({"move_to", "rotate", "execute_task"})
# Task wording the rule planner's coordinate parser does not read.
_NUMBER = r"-?\d+(?:\.\d+)?"
_SPEED_IN_TASK = re.compile(
    rf"\b(?:at\s+)?(?:a\s+)?speed\s*(?:of\s+|[:=]\s*)?{_NUMBER}(?:\s*m/s(?:ec(?:ond)?)?)?"
    rf"|\bat\s+{_NUMBER}\s*m/s(?:ec(?:ond)?)?",
    re.IGNORECASE,
)
_XY_IN_TASK = re.compile(
    rf"\bx\s*=\s*({_NUMBER})\s*,?\s*y\s*=\s*({_NUMBER})", re.IGNORECASE
)
_BARE_PAIR_IN_TASK = re.compile(
    rf"\b(to|at)\s+({_NUMBER})\s+({_NUMBER})(?![\w.])", re.IGNORECASE
)
_NO_TARGET = (
    "No target: this task gives no coordinates for where to drive, and the robot "
    "will not guess one. Give them, like 'go to (3, 3)' or 'deliver from (1, 1) "
    "to (5, 1)'."
)
_WHICH_END = (
    "Not planned: this task names one place, and it is not clear that it is the "
    "drop-off, so the robot will not guess. To deliver from where the robot is, "
    "say 'deliver to (5, 1)'; to name both ends, 'deliver from (1, 1) to (5, 1)'; "
    "to pick something up, 'pick up the box at (1, 2)'."
)
_NO_PICK_UP = (
    "Not planned: this delivery names only its drop-off, and where to pick up is "
    "not known, so the robot will not guess. Name both ends, like 'deliver from "
    "(1, 1) to (5, 1)'."
)
_PICK_UP_NOT_FIRST = (
    "Not planned: the first place this delivery names is not clearly its pick-up, "
    "and the rule planner picks up at the first place and drops off at the last, so "
    "the robot could drive it the wrong way round. Name the pick-up first, like "
    "'deliver from (1, 1) to (5, 1)'."
)
_NOT_UNDERSTOOD = (
    "Not planned: the rule planner did not recognise this task, so the robot "
    "will not do something else and call it done. It understands: 'go to (x, y)', "
    "'pick up the box at (x, y)', 'deliver from (x1, y1) to (x2, y2)', "
    "'rotate 90 degrees', 'stop' and 'report status'. For other tasks, use "
    "move_to and rotate directly, or start the server with --provider llm."
)
# How the refusals above end; _llm_failed_hint() replaces it when the LLM failed.
_START_WITH_LLM = ", or start the server with --provider llm."
_MANY_TARGETS = (
    "Not planned: this task names more than one place to drive, and the rule "
    "planner would drive to only some of them and drop the rest, so the robot will "
    "not move. Send one target per call, like 'go to (1, 1)', then 'go to (3, 3)'. "
    "A delivery may name two: 'deliver from (1, 1) to (5, 1)'."
)
_MANY_MOTIONS = (
    "Not planned: this task asks for a turn together with a drive, more than one "
    "turn, or a turn repeated, and the rule planner would make only one of them "
    "and drop the rest, so the robot will not move. Send one motion per call, like "
    "'rotate 90 degrees', then 'go to (1, 1)', or call rotate and move_to directly."
)
_TWO_DIRECTIONS = (
    "Not planned: this turn names both directions (left and right, or clockwise "
    "and anticlockwise), and the rule planner would turn one way only, so the "
    "robot will not move. Send one turn per call with one direction, like 'turn "
    "right 90 degrees', or call rotate with angle_rad (positive turns left)."
)
_DROPPED_PICK = (
    "Not planned: this task asks for a drive and then a pick-up, and the rule "
    "planner would make only the drive and drop the pick-up, so the robot will "
    "not move. Say where to pick up in one task, like 'pick up the box at (5, 3)', "
    "which drives there and picks."
)
_DROPPED_RETURN = (
    "Not planned: this task asks the robot to come back, but names no place to "
    "come back to, and the rule planner would make only the drive out and drop "
    "the way back, so the robot will not move. Send each leg as its own call "
    "with its coordinates, like 'go to (1, 1)', then 'go to (0, 0)'."
)
_DROPPED_ACTION = (
    "Not planned: this task asks for something after the drive (like a wait or "
    "a photo) that the rule planner does not make, and it would make only the "
    "drive and drop the rest, so the robot will not move. The rule planner "
    "makes drives, pick-ups, deliveries, one turn, stop and status reports. "
    "Send the drive alone, like 'go to (1, 1)', and do the rest yourself, or "
    "start the server with --provider llm."
)
_PLACE_UNCLEAR = (
    "Not planned: this task names a place, but the rule planner could read only "
    "part of it, so the robot will not guess. Give each place by its exact name or "
    "its coordinates, with nothing else around it, like 'go to dock' or 'deliver "
    "the package from dock to (5, 1)'."
)
_REPEAT_WORD = re.compile(r"\b(?:twice|thrice|again|times)\b")
_NO_ANGLE = (
    "Not planned: this task asks to turn but gives no angle with a unit, and the "
    "robot will not guess one. Give it, like 'rotate 90 degrees' or 'turn right "
    "45 degrees', or call rotate with angle_rad."
)
_SPEED_NO_DRIVE = (
    "Not planned: this task names a speed, but the plan has no drive to apply it "
    "to, and the robot will not drop it with no word. A speed in a task sets the "
    "drive speed, like 'go to (1, 2) at 0.2 m/s'; to turn at a set speed, call "
    "rotate with speed."
)
# How often the stop is repeated while a motion call is still unwinding.
HALT_REPEAT_S = 0.2
# How long a reply waits for a pending stop to be confirmed. The stop itself has
# already been sent.
STOP_CONFIRM_S = 0.5
STOP_CONFIRM_POLL_S = 0.05
# --audit-log: longest "detail" kept on a line.
AUDIT_DETAIL_CHARS = 500
# How long a motion call may wait for the stdin thread to reach pending input.
STDIN_SETTLE_S = 0.25
STDIN_SETTLE_POLL_S = 0.001
# How long exit waits for the stop after a client loss to be logged.
HALT_JOIN_S = 1.0
# How long exit waits for a status read that a move left running.
STATUS_JOIN_S = 1.0
# How often a motion call whose request carries a progressToken reports
# progress. Clients reset their idle timeout on each notification.
PROGRESS_INTERVAL_S = 5.0

INSTRUCTIONS = (
    "These tools control a robot through APYROBO's safety enforcer. "
    "Call robot_status first to see the robot, its position and the active "
    "safety policy. Motion requests may be changed or refused by the policy: "
    "read each result, and when a command is refused, pick a different "
    "target rather than retrying the same one. stop is always allowed."
)

# How many no-go zones (and, apart, allowed areas) the instructions spell out
# before saying how many more there are: the instructions reach the model on
# every session, so a long zone list stays in robot_status.
INSTRUCTION_ZONES_SHOWN = 3
# The same for the places the policy file names.
INSTRUCTION_PLACES_SHOWN = 10


def _limit_num(value: float) -> str:
    return f"{value:g}"


def _zone_text(zone: dict[str, Any]) -> str:
    if "points" in zone:
        corners = "polygon " + ", ".join(
            f"({_limit_num(x)}, {_limit_num(y)})" for x, y in zone["points"]
        )
    else:
        corners = (
            f"({_limit_num(zone['x_min'])}, {_limit_num(zone['y_min'])})"
            f"-({_limit_num(zone['x_max'])}, {_limit_num(zone['y_max'])})"
        )
    name = zone.get("name")
    return f"{name} {corners}" if isinstance(name, str) and name else corners


def _zones_text(zones: list[dict[str, Any]]) -> str:
    shown = [_zone_text(z) for z in zones[:INSTRUCTION_ZONES_SHOWN]]
    more = len(zones) - len(shown)
    if more:
        shown.append(f"and {more} more")
    return ", ".join(shown)


class ToolError(Exception):
    """A tool ran but could not do what was asked (reported as isError).

    *structured*, when given, goes out as the result's ``structuredContent``
    beside the text, for clients that negotiated 2025-06-18 or later.
    """

    def __init__(self, message: str, structured: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.structured = structured


# structuredContent arrived in MCP 2025-06-18; older clients get text only.
STRUCTURED_CONTENT_SINCE = "2025-06-18"


def _refusal_content(policy: str, violation: dict[str, Any] | None) -> dict[str, Any]:
    """The machine-readable side of a safety refusal.

    ``code`` is the enforcer's violation type (``collision_zone``,
    ``outside_allowed_area``, ``battery_below_minimum``, ...), or
    ``safety_violation`` when the enforcer recorded none; ``violation`` holds
    the rest of what the enforcer recorded (the zone, the allowed areas, the
    limit that tripped).
    """
    record = dict(violation or {})
    code = record.pop("type", None)
    record.pop("message", None)
    return {
        "status": "refused",
        "code": code if isinstance(code, str) and code else "safety_violation",
        "policy": policy,
        "violation": _jsonable(record),
    }


# What an agent can do next, for refusals where "Choose a different target."
# is not the whole answer. Added after the existing sentence, so the text
# a client already matches on stays a prefix.
_NEXT_STEP = {
    "collision_zone_path": (
        "The route is checked as a straight line from where the robot starts, "
        "so a target past the zone may still be reached in shorter moves whose "
        "straight lines go around it."
    ),
    "allowed_area_path": (
        "The route is checked as a straight line from where the robot starts, "
        "so the target may still be reached in shorter moves that each stay "
        "inside the allowed areas."
    ),
    "path_unchecked": (
        "A different target will not help while the position is unknown: call "
        "robot_status, and send the move again once it reports a position."
    ),
    "battery_below_minimum": (
        "No move will run until the battery is back above that minimum: charge "
        "the robot before sending another move."
    ),
    "battery_insufficient": (
        "A nearer target may still be in range; otherwise charge the robot first."
    ),
}


def _next_step(violation: dict[str, Any] | None) -> str:
    """The sentence a refusal adds after 'Choose a different target.', or ''."""
    code = (violation or {}).get("type")
    extra = _NEXT_STEP.get(code) if isinstance(code, str) else None
    return f" {extra}" if extra else ""


class AuditLog:
    """``--audit-log``: one JSON line per motion decision, on disk at once.

    Each line is synced before :meth:`record` returns, so what was written
    survives a crash, and the file is opened for each line, so it can be
    rotated while the server runs. :meth:`record` raises ``OSError`` when the
    line could not be written.

    Each line ends with ``prev``, the SHA-256 (hex) of the line before it in
    the same file, without its newline; the first line of a file chains to
    the hash of nothing, so a rotated file starts a new chain. ``apyrobo mcp
    audit verify`` checks the chain. The previous line is read back from the
    file, so a file another process appended to still chains; a pipe, which
    cannot be read back, chains to the last line this server wrote.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = path
        try:
            with open(path, "ab"):  # Fail at start, not at the first move.
                pass
        except OSError as exc:
            # The bare "[Errno 2] No such file or directory: 'x'" does not say
            # which flag is wrong; this is often the only line a client shows.
            reason = exc.strerror or str(exc)
            err = OSError(
                f"cannot open the --audit-log file {path} for append ({reason}); "
                "give a file in a folder that exists and you can write to"
            )
            err.errno = exc.errno
            raise err from exc
        # Only used when the file cannot be read back (a pipe).
        self._last_line: bytes | None = None

    def record(self, entry: dict[str, Any]) -> None:
        # "a+": appends like "a", and the last line can be read back.
        with open(self.path, "a+b", buffering=0) as log:
            last = _last_line(log)
            if last is None:
                last = self._last_line if self._last_line is not None else b""
                torn = False
            else:
                # A line cut short by a crash stays a line of its own.
                last, torn = last
            entry = dict(entry, prev=hashlib.sha256(last).hexdigest())
            line = json.dumps(_finite(entry), separators=(",", ":")).encode()
            data = (b"\n" if torn else b"") + line + b"\n"
            if log.write(data) != len(data):
                raise OSError(errno.EIO, "short write")
            self._last_line = line
            try:
                os.fsync(log.fileno())
            except OSError as exc:
                # Pipes and character devices have nothing to sync.
                if exc.errno not in (errno.EINVAL, errno.ENOTSUP):
                    raise


#: How far back from the end of an audit log to look for the last line.
_TAIL_CHUNK = 64 * 1024


def _last_line(log: IO[bytes]) -> tuple[bytes, bool] | None:
    """The last line of the file *log* is open on, without its newline, and
    whether that line was cut short (no newline at the end of the file).

    ``(b"", False)`` for an empty file; None if the file cannot be read back.
    """
    try:
        with open(log.fileno(), "rb", closefd=False) as reader:
            end = reader.seek(0, os.SEEK_END)
            if end == 0:
                return b"", False
            tail = b""
            pos = end
            while True:
                step = min(_TAIL_CHUNK, pos)
                pos -= step
                reader.seek(pos)
                tail = reader.read(step) + tail
                body = tail[:-1] if tail.endswith(b"\n") else tail
                if b"\n" in body or pos == 0:
                    break
    except (OSError, ValueError):
        return None
    torn = not tail.endswith(b"\n")
    body = tail if torn else tail[:-1]
    return body.rsplit(b"\n", 1)[-1], torn


def _finite(value: Any) -> Any:
    """*value* with NaN and infinities as strings: the log stays strict JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite(v) for v in value]
    return value


def _num(args: dict[str, Any], key: str, *, required: bool = True) -> float | None:
    value = args.get(key)
    if value is None:
        if required and key in args:
            # A client that cannot encode a value (1e400, NaN) may send null.
            raise ToolError(f"Argument '{key}' must be a number, got null.")
        if required:
            raise ToolError(f"Missing required argument '{key}'.")
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolError(f"Argument '{key}' must be a number, got {value!r}.")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        # JSON parsers accept NaN/Infinity literals and overflow 1e400 to inf;
        # none of them is a position or a speed. Refuse before the robot moves.
        raise ToolError(f"Argument '{key}' must be a finite number, got {value!r}.")
    return number


def _move_speed(args: dict[str, Any]) -> float | None:
    """The optional linear ``speed`` of a move: finite and above 0."""
    speed = _num(args, "speed", required=False)
    if speed is not None and speed <= 0:
        # 0 used to run the move at the default speed and report it moved.
        raise ToolError(
            f"Argument 'speed' must be more than 0 m/s, got {speed!r}. "
            "Leave it out for the default speed; call stop to stop."
        )
    return speed


def _turn_speed(args: dict[str, Any]) -> float | None:
    """The optional angular ``speed`` of a rotate: finite and not 0."""
    speed = _num(args, "speed", required=False)
    if speed == 0:
        raise ToolError(
            f"Argument 'speed' must be a turn rate other than 0 rad/s, got {speed!r}. "
            "Leave it out for the default speed; call stop to stop."
        )
    return speed


def _str(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"Argument '{key}' must be a non-empty string.")
    return value.strip()


def _jsonable(value: Any) -> Any:
    """Best-effort conversion of enums, tuples and models to plain JSON."""
    return json.loads(json.dumps(value, default=lambda o: getattr(o, "value", str(o))))


def _rule_coordinates_text(task: str) -> str:
    """Spell a task's coordinates the way the rule planner parses them.

    "move to 3 3 at speed 2" becomes "move to (3, 3)": a bare pair after
    to/at and x=3 y=3 turn into (3, 3), and a speed is dropped so that it is
    not read as a coordinate.
    """
    text = _SPEED_IN_TASK.sub(" ", task)
    text = _XY_IN_TASK.sub(r"(\1, \2)", text)
    return _BARE_PAIR_IN_TASK.sub(r"\1 (\2, \3)", text)


#: Said in a reply when a drive went through Nav2, which takes no speed.
SPEED_NOT_APPLIED = (
    "The speed limit was not applied to this drive: on ros2:// a Nav2 goal carries "
    "no speed, so the robot drove at whatever speed Nav2's controller is configured "
    "for. Set the limit in Nav2's controller parameters."
)

#: Said after a stop when the adapter reports that the stop is still pending.
#: The audit log recognises the reply by this text.
STOP_NOT_CONFIRMED = (
    "The stop was requested, but the robot has not confirmed it: it may still be "
    "moving. Use its own e-stop."
)

#: Said in a reply when a Nav2 drive got the limit but the controller's own
#: top speed could not be read to check it against.
SPEED_NOT_CHECKED = (
    "The speed limit was sent to Nav2 but not checked against the controller's own "
    "top speed, which could not be read (unknown controller, several controllers, or "
    "no answer from controller_server). On a Regulated Pure Pursuit or MPPI "
    "controller a limit above that speed raises the robot's speed: keep --max-speed "
    "at or below it."
)

#: Said in a reply when another node also publishes Nav2 speed limits.
SPEED_SHARED = (
    "Another node also publishes on Nav2's speed_limit topic (a costmap speed "
    "filter, for one). Its next message replaces the limit sent for this drive: "
    "entering a speed zone sets that zone's limit, even above the policy's, and "
    "leaving one lifts the limit for the rest of the goal. Keep zone limits and "
    "the controller's own top speed at or below what you would allow."
)


def _move_to_description(places: bool) -> str:
    """move_to's description; with named places it says a name may be sent."""
    where = (
        "Drive to (x, y) in metres, or to a place the policy file names (send "
        "place instead of x and y)."
        if places
        else "Drive to (x, y) in metres."
    )
    return (
        f"{where} Checked by the safety policy first: speed may be clamped, and "
        "targets inside a no-go zone or outside the allowed areas are refused."
    )


class RobotToolbox:
    """The tools the MCP server exposes, bound to one robot and one policy."""

    def __init__(
        self,
        robot: Any,
        enforcer: Any,
        agent: Any,
        robot_uri: str,
    ) -> None:
        self.robot = robot
        self.enforcer = enforcer
        self.agent = agent
        self.robot_uri = robot_uri
        # Named places from the policy file, name -> (x, y), set by build_server.
        self._places: dict[str, tuple[float, float]] = {}
        # --max-move-seconds, set by MCPServer: plan_task says when a plan's
        # estimated time is over it.
        self.max_move_seconds: float | None = None
        # Set while a motion call is being stopped: why execute_task ends early.
        self.stop_reason: str | None = None
        # --confirm-moves on execute_task: the plan the last question showed,
        # and the plan the user said yes to, which execute_task then runs
        # instead of planning again.
        self.last_plan: tuple[str, Any, dict[str, Any]] | None = None
        self.approved_plan: tuple[str, Any, dict[str, Any]] | None = None
        self.last_refusal: str | None = None
        self.last_refusal_structured: dict[str, Any] | None = None
        # One server per robot on this machine: taken by the first motion
        # call, held for the server's life. None for in-process robots.
        from apyrobo.robot_lock import RobotLock, needs_lock

        self.robot_lock: RobotLock | None = RobotLock(robot_uri) if needs_lock(robot_uri) else None
        self._tools: dict[str, tuple[dict[str, Any], Callable[[dict[str, Any]], Any]]] = {}
        self._register()

    @property
    def places(self) -> dict[str, tuple[float, float]]:
        """Named places from the policy file, name -> (x, y) in metres."""
        return self._places

    @places.setter
    def places(self, places: dict[str, tuple[float, float]]) -> None:
        # move_to offers a ``place`` argument only when there are names to send.
        self._places = dict(places)
        spec, _ = self._tools["move_to"]
        spec["description"] = _move_to_description(bool(self._places))
        schema = spec["inputSchema"]
        if self._places:
            schema["properties"]["place"] = {
                "type": "string",
                "enum": list(self._places),
                "description": (
                    "A place the policy file names, sent instead of x and y; "
                    "the robot drives to its coordinates."
                ),
            }
            schema["required"] = []
        else:
            schema["properties"].pop("place", None)
            schema["required"] = ["x", "y"]

    def move_target(self, args: dict[str, Any]) -> tuple[float, float, str | None]:
        """Where a move_to call drives: (x, y, place name or None).

        Either ``place`` or ``x`` and ``y``, never both. A place name compares
        like in tasks (case, extra spaces and a leading "the" do not count);
        an unknown one is refused with the names the server knows.
        """
        place = args.get("place")
        if place is None or not self._places:
            x, y = _num(args, "x"), _num(args, "y")
            assert x is not None and y is not None  # required: _num raised otherwise
            return x, y, None
        # Models often fill unused optional fields with null; only a real
        # coordinate next to a place is ambiguous.
        if args.get("x") is not None or args.get("y") is not None:
            raise ToolError(
                "Send either place or x and y to move_to, not both. The robot did not move."
            )
        if not isinstance(place, str) or not place.strip():
            raise ToolError(f"Argument 'place' must be a place name, got {place!r}.")
        key = place_key(place)
        for name, (x, y) in self._places.items():
            if place_key(name) == key:
                return x, y, name
        raise ToolError(
            f"Unknown place {place!r}; the robot did not move. "
            f"{known_places_text(self._places)}"
        )

    # -- registry ------------------------------------------------------

    def _add(
        self,
        name: str,
        description: str,
        properties: dict[str, Any],
        required: list[str],
        handler: Callable[[dict[str, Any]], Any],
        *,
        title: str,
        read_only: bool,
        open_world: bool,
        destructive: bool = True,
        idempotent: bool = False,
    ) -> None:
        # Hints for the client's approval prompts (MCP ToolAnnotations).
        # destructiveHint and idempotentHint only mean something when the
        # tool is not read-only, so read-only tools leave them out.
        annotations: dict[str, Any] = {
            "title": title,
            "readOnlyHint": read_only,
            "openWorldHint": open_world,
        }
        if not read_only:
            annotations["destructiveHint"] = destructive
            annotations["idempotentHint"] = idempotent
        spec = {
            "name": name,
            "title": title,
            "description": description,
            "inputSchema": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
            "annotations": annotations,
        }
        self._tools[name] = (spec, handler)

    def _register(self) -> None:
        speed = {
            "type": "number",
            "description": "Requested speed. Values above the policy limit are clamped.",
        }
        self._add(
            "robot_status",
            "Robot id, position (m), heading (rad), health, and the active safety "
            "policy (speed limit, no-go zones).",
            {},
            [],
            self._robot_status,
            title="Robot status",
            read_only=True,
            open_world=True,
        )
        self._add(
            "list_capabilities",
            "What this robot can do (navigate, rotate, pick, place, …) and its sensors.",
            {},
            [],
            self._list_capabilities,
            title="List robot capabilities",
            read_only=True,
            open_world=True,
        )
        self._add(
            "move_to",
            _move_to_description(False),
            {
                "x": {"type": "number", "description": "Target x in metres."},
                "y": {"type": "number", "description": "Target y in metres."},
                "speed": {**speed, "description": speed["description"] + " (m/s)"},
            },
            ["x", "y"],
            self._move_to,
            title="Move robot to a point",
            read_only=False,
            open_world=True,
        )
        self._add(
            "rotate",
            "Rotate in place by angle_rad radians (positive = counter-clockwise).",
            {
                "angle_rad": {"type": "number", "description": "Angle in radians."},
                "speed": {**speed, "description": speed["description"] + " (rad/s)"},
            },
            ["angle_rad"],
            self._rotate,
            title="Rotate robot in place",
            read_only=False,
            open_world=True,
        )
        self._add(
            "stop",
            "Stop all motion now. Always allowed.",
            {},
            [],
            self._stop,
            title="Stop the robot",
            read_only=False,
            open_world=True,
            destructive=False,
            idempotent=True,
        )
        self._add(
            "plan_task",
            "Turn a natural-language task into a skill plan without moving the "
            "robot. Returns the ordered skills, their parameters, a confidence "
            "estimate and, where the robot drives straight, an estimated duration.",
            {"task": {"type": "string", "description": "e.g. 'deliver the package to (5, 1)'"}},
            ["task"],
            self._plan_task,
            title="Plan a task (no motion)",
            read_only=True,
            open_world=False,
        )
        self._add(
            "execute_task",
            "Plan a natural-language task and run it. Every step goes through the "
            "safety policy; the run stops at the first refused step and says why.",
            {"task": {"type": "string", "description": "e.g. 'deliver the package to (5, 1)'"}},
            ["task"],
            self._execute_task,
            title="Plan and run a task",
            read_only=False,
            open_world=True,
        )
        self._add(
            "safety_report",
            "Every safety intervention (e.g. clamped speed) and violation (e.g. "
            "refused target) since the server started.",
            {},
            [],
            self._safety_report,
            title="Safety report",
            read_only=True,
            open_world=False,
        )

    def list_tools(self) -> list[dict[str, Any]]:
        return [spec for spec, _ in self._tools.values()]

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    def unknown_tool_text(self, name: Any) -> str:
        """The error for a tools/call whose name is missing or not a tool here."""
        tools = ", ".join(sorted(self._tools))
        if name is None or (isinstance(name, str) and not name.strip()):
            return f"Missing tool name: tools/call needs params.name, one of: {tools}"
        if not isinstance(name, str):
            return f"Tool name must be a string, got {name!r}; one of: {tools}"
        close = difflib.get_close_matches(name, list(self._tools), n=1)
        hint = f" (did you mean {close[0]!r}?)" if close else ""
        return f"Unknown tool: {name!r}{hint}; this server has: {tools}"

    def check_arguments(self, name: str, arguments: dict[str, Any]) -> None:
        """Refuse argument names a motion tool's schema does not list.

        A caller that writes ``velocity`` or ``max_speed`` for ``speed`` would
        otherwise get the default speed and a success reply. Only motion tools
        are checked, so a host that adds its own arguments to read-only calls
        keeps working.
        """
        if name not in MOTION_TOOLS:
            return
        spec, _ = self._tools[name]
        known = spec["inputSchema"]["properties"]
        unknown = sorted(str(key) for key in arguments if key not in known)
        if unknown:
            names = ", ".join(f"'{key}'" for key in unknown)
            allowed = ", ".join(f"'{key}'" for key in known)
            plural = "s" if len(unknown) > 1 else ""
            raise ToolError(
                f"Unknown argument{plural} {names} for {name}; it takes {allowed}. "
                "The robot did not move."
            )

    def claim_robot(self, name: str) -> None:
        """Refuse a motion call while another server drives this robot.

        The first motion call takes the robot's lock (see
        :mod:`apyrobo.robot_lock`); read-only tools and ``stop`` never need it.
        """
        if name not in MOTION_TOOLS or self.robot_lock is None:
            return
        from apyrobo.robot_lock import RobotInUseError

        try:
            self.robot_lock.acquire()
        except RobotInUseError as exc:
            who = f"pid {exc.pid}" if exc.pid is not None else "pid unknown"
            raise ToolError(
                f"REFUSED: another apyrobo mcp server on this machine ({who}) is "
                f"driving {self.robot_uri}, so {name} did not run. The robot did not "
                "move. Send motion through that server, or stop it first; "
                f"robot_status and stop still work here. Lock file: {exc.path}",
                structured={
                    "status": "refused",
                    "code": "robot_in_use",
                    "policy": self.enforcer.policy.name,
                    "violation": {
                        "robot_uri": self.robot_uri,
                        "pid": exc.pid,
                        "lock_file": str(exc.path),
                    },
                },
            ) from exc

    def call(self, name: str, arguments: dict[str, Any]) -> Any:
        _, handler = self._tools[name]
        self.check_arguments(name, arguments)
        self.claim_robot(name)
        result = handler(arguments)
        if name in MOTION_TOOLS:
            # The agent's move is over: whoever drives the robot next must not
            # be stopped for leaving its target.
            self.enforcer.end_watch_if_arrived()
        return result

    def confirmation_prompt(self, name: str, arguments: dict[str, Any]) -> str | None:
        """What the user is asked to confirm under --confirm-moves.

        Shows the target and the speed the policy will actually allow; for
        execute_task, each step of the plan that will run. Returns None for
        a move or a plan the policy refuses anyway (a target in a no-go zone
        or outside the allowed areas, or a route that crosses a zone or
        leaves the areas) and for a task that cannot be planned, so the user
        is not asked to approve something that will be refused.
        For execute_task the plan shown is kept in ``last_plan``: the server
        hands it to ``approved_plan`` on a yes, and that plan is the one run.
        Raises ToolError for invalid arguments.
        """
        self.check_arguments(name, arguments)
        try:
            self.claim_robot(name)
        except ToolError:
            # Refused when it runs (with its code); nothing to ask about.
            self.last_refusal = self.last_refusal_structured = None
            return None
        p = self.enforcer.policy
        if name == "move_to":
            self.last_refusal = self.last_refusal_structured = None
            x, y, place = self.move_target(arguments)
            speed = _move_speed(arguments)
            from apyrobo.safety.enforcer import SafetyEnforcer, SafetyViolation

            if any(SafetyEnforcer._point_in_zone(x, y, z) for z in p.collision_zones):
                return None
            if self.enforcer.outside_allowed_areas(x, y):
                return None
            violations_before = len(self.enforcer.violations)
            try:
                if self.enforcer.route_fault(x, y) is not None:
                    return None
            except SafetyViolation as exc:
                # The route could not be checked (position or planner
                # unreadable). Refuse now: the move must not skip the
                # question and then run unasked if the next read works.
                recorded = self.enforcer.violations[violations_before:]
                violation = recorded[-1] if recorded else None
                self.last_refusal = (
                    f"REFUSED by safety policy '{p.name}': {exc}. "
                    "The robot did not move. Choose a different target."
                    + _next_step(violation)
                )
                self.last_refusal_structured = _refusal_content(p.name, violation)
                return None
            where = f"{place} (x={x}, y={y})" if place else f"x={x}, y={y}"
            return f"Allow the robot to move to {where} at {self._drive_speed_text(speed)}?"
        if name == "rotate":
            angle = _num(arguments, "angle_rad")
            speed = _turn_speed(arguments)
            return f"Allow the robot to rotate by {angle} rad at {self._turn_speed_text(speed)}?"
        task = _str(arguments, "task")
        self.last_plan = self.last_refusal = self.last_refusal_structured = None
        graph, plan = self._plan(task)
        if plan.get("reason") or not plan["steps"]:
            return None  # execute_task refuses it without moving
        refused = self._plan_refusal_detail(plan["steps"], "The robot did not move.")
        if refused is not None:
            self.last_refusal, self.last_refusal_structured = refused
            return None
        self.last_plan = (task, graph, plan)
        lines = [f"Allow the robot to carry out the task {task!r}? It will run this plan:"]
        for number, step in enumerate(plan["steps"], start=1):
            lines.append(f"{number}. {self._step_text(step)}")
        return "\n".join(lines)

    def _drive_speed_text(self, speed: float | None) -> str:
        limit = self.enforcer.policy.max_speed
        if not self.speed_limit_applies():
            return (
                "the speed Nav2's controller is configured for (on this robot the "
                f"{limit} m/s policy limit does not reach the drive)"
            )
        if speed is None:
            return f"default speed (policy limit {limit} m/s)"
        if speed > limit:
            return f"{limit} m/s (requested {speed}, clamped to the policy limit)"
        return f"{speed} m/s"

    def _turn_speed_text(self, speed: float | None) -> str:
        limit = self.enforcer.policy.max_angular_speed
        if speed is None:
            return f"default speed (policy limit {limit} rad/s)"
        if abs(speed) > limit:
            return f"{limit} rad/s (requested {speed}, clamped to the policy limit)"
        return f"{speed} rad/s"

    def _step_text(self, step: dict[str, Any]) -> str:
        """One plan step as the user reads it in a confirmation question."""
        params = step.get("parameters") or {}
        if step["skill_id"].startswith("navigate_to"):
            x = float(params.get("x", 0.0))
            y = float(params.get("y", 0.0))
            return f"Drive to x={x}, y={y} at {self._drive_speed_text(params.get('speed'))}"
        if step["skill_id"].startswith("rotate"):
            return (
                f"Turn by {params.get('angle_rad')} rad at "
                f"{self._turn_speed_text(params.get('speed'))}"
            )
        shown = ", ".join(f"{k}={v}" for k, v in params.items() if v is not None)
        return f"{step['name']} ({shown})" if shown else str(step["name"])

    # -- helpers -------------------------------------------------------

    def limits_text(self, confirm_moves: bool = False) -> str:
        """The active limits in a sentence or two, for the server's instructions."""
        p = self.enforcer.policy
        if self.speed_limit_applies():
            speed = f"driving at most {_limit_num(p.max_speed)} m/s"
        else:
            speed = (
                "driving at the speed Nav2's controller is configured for (the "
                f"{_limit_num(p.max_speed)} m/s policy limit does not reach this robot's drive)"
            )
        parts = [f"{speed}, turning at most {_limit_num(p.max_angular_speed)} rad/s"]
        zones = list(p.collision_zones)
        if zones:
            how = "(x_min, y_min)-(x_max, y_max)"
            if any("points" in z for z in zones):
                how = "as (x_min, y_min)-(x_max, y_max) or polygon corners"
            parts.append(f"no-go zones {how} in metres: " + _zones_text(zones))
        else:
            parts.append("no no-go zones")
        if p.allowed_areas:
            areas = _zones_text(list(p.allowed_areas))
            parts.append(f"targets only inside the allowed areas {areas}")
        if getattr(self.enforcer, "_battery_monitor", None) is not None:
            parts.append(f"no new move below {_limit_num(p.min_battery_pct)}% battery")
        if getattr(p, "check_zones_during_move", False) and (zones or p.allowed_areas):
            parts.append(
                "a move is stopped if the position the robot reports enters a no-go zone "
                "or leaves the allowed areas while it drives (checked every "
                f"{_limit_num(p.watchdog_interval)} s)"
            )
        text = f"Active limits ({p.name} policy): " + "; ".join(parts) + "."
        if confirm_moves:
            text += " Every move and task asks the user to confirm before it runs."
        return text + " robot_status has the full policy."

    def places_text(self) -> str:
        """The named places for the server's instructions; empty without any."""
        if not self.places:
            return ""
        shown = [
            f"{name} ({_limit_num(x)}, {_limit_num(y)})"
            for name, (x, y) in list(self.places.items())[:INSTRUCTION_PLACES_SHOWN]
        ]
        more = len(self.places) - len(shown)
        if more:
            shown.append(f"and {more} more in robot_status")
        text = (
            "Places the user named, (x, y) in metres: " + ", ".join(shown) + ". To go to "
            "one, call move_to with place set to its name"
        )
        if self._rule_planner():
            return text + (
                ", or name it in plan_task or execute_task, like "
                f"'go to {next(iter(self.places))}'."
            )
        return text + "; plan_task and execute_task are not given the names."

    def _rule_planner(self) -> bool:
        """True when tasks go straight to the rule planner."""
        from apyrobo.skills.agent import RuleBasedProvider

        return isinstance(getattr(self.agent, "provider", None), RuleBasedProvider)

    def _policy_summary(self) -> dict[str, Any]:
        p = self.enforcer.policy
        summary: dict[str, Any] = {
            "name": p.name,
            "max_speed_m_s": p.max_speed,
            "max_angular_speed_rad_s": p.max_angular_speed,
            "no_go_zones": [dict(z) for z in p.collision_zones],
        }
        if p.allowed_areas:
            summary["allowed_areas"] = [dict(a) for a in p.allowed_areas]
        summary["check_zones_during_move"] = bool(getattr(p, "check_zones_during_move", False))
        summary["watchdog_interval_s"] = p.watchdog_interval
        return summary

    def speed_limit_applies(self) -> bool:
        """False when the robot ignores the speed it is sent (ros2:// through Nav2)."""
        adapter = getattr(self.robot, "_adapter", None)
        return getattr(adapter, "speed_limit_applies", True) is not False

    def speed_limit_checked(self) -> bool:
        """False when a Nav2 limit could not be checked against the controller's top speed."""
        adapter = getattr(self.robot, "_adapter", None)
        return getattr(adapter, "speed_limit_checked", True) is not False

    def speed_limit_shared(self) -> bool:
        """True when another node also publishes Nav2 speed limits (ros2://)."""
        adapter = getattr(self.robot, "_adapter", None)
        return getattr(adapter, "speed_limit_shared", False) is True

    def _drove_shared(self, moves_before: int) -> bool:
        """True when a move ran since *moves_before* with its limit open to replacement."""
        moves = getattr(self.enforcer, "moves_sent", 0)
        return (
            isinstance(moves, int) and moves > moves_before
            and self.speed_limit_applies() and self.speed_limit_shared()
        )

    def speed_notes(self, moves_before: int) -> dict[str, Any]:
        """The speed_* reply fields for the moves run since *moves_before*."""
        if self._drove_unlimited(moves_before):
            return {"speed_limit_applied": False, "speed_note": SPEED_NOT_APPLIED}
        fields: dict[str, Any] = {}
        notes = []
        if self._drove_unchecked(moves_before):
            fields["speed_limit_checked"] = False
            notes.append(SPEED_NOT_CHECKED)
        if self._drove_shared(moves_before):
            fields["speed_limit_shared"] = True
            notes.append(SPEED_SHARED)
        if notes:
            fields["speed_note"] = " ".join(notes)
        return fields

    def arrival_fields(self, moves_before: int) -> dict[str, Any]:
        """``arrival`` for a reply after a ros2:// drive that Nav2 called a success.

        Nav2's "succeeded" is its goal checker's verdict; ``arrival`` adds the
        map-frame pose read right after it and its distance from the goal, and
        ``arrival_note`` says when that pose is beyond the goal tolerance or
        could not be read. Empty when no drive ran or the adapter has no check.
        """
        moves = getattr(self.enforcer, "moves_sent", 0)
        if not (isinstance(moves, int) and moves > moves_before):
            return {}
        arrival = getattr(getattr(self.robot, "_adapter", None), "last_arrival", None)
        if not isinstance(arrival, dict):
            return {}
        fields: dict[str, Any] = {"arrival": {k: v for k, v in arrival.items() if k != "note"}}
        if arrival.get("note"):
            fields["arrival_note"] = arrival["note"]
        return fields

    def _drove_unchecked(self, moves_before: int) -> bool:
        """True when a move ran since *moves_before* with a limit Nav2 got unchecked."""
        moves = getattr(self.enforcer, "moves_sent", 0)
        return (
            isinstance(moves, int) and moves > moves_before
            and self.speed_limit_applies() and not self.speed_limit_checked()
        )

    def _drove_unlimited(self, moves_before: int) -> bool:
        """True when a move ran since *moves_before* and its speed limit did not apply."""
        moves = getattr(self.enforcer, "moves_sent", 0)
        return isinstance(moves, int) and moves > moves_before and not self.speed_limit_applies()

    def _position(self) -> dict[str, float]:
        x, y = self.enforcer.get_position()
        return {"x": float(x), "y": float(y)}

    def _position_fields(self) -> dict[str, Any]:
        """``position`` for a reply, or null and a ``position_note`` saying why.

        By the time a move or a stop replies, the robot has moved or stopped.
        Letting a failed read raise here would tell the agent that it did not.
        """
        try:
            here = self._position()
            if not all(math.isfinite(v) for v in here.values()):
                raise ValueError(f"the robot reported ({here['x']}, {here['y']})")
        except Exception as exc:
            logger.warning("MCP: could not read the robot's position: %s", exc)
            return {
                "position": None,
                "position_note": f"The robot's position could not be read: {exc}",
            }
        return {"position": here}

    def _heading(self) -> float | None:
        """The heading in radians, or None when it cannot be read."""
        try:
            heading = float(self.enforcer.get_orientation())
        except Exception as exc:
            logger.warning("MCP: could not read the robot's heading: %s", exc)
            return None
        return heading if math.isfinite(heading) else None

    def _guarded(self, action: Callable[[], Any]) -> list[dict[str, Any]]:
        """Run *action*; turn a safety refusal into a readable ToolError.

        Returns the interventions (e.g. clamped speed) the action caused.
        """
        from apyrobo.safety.enforcer import SafetyViolation

        before = len(self.enforcer.interventions)
        violations_before = len(self.enforcer.violations)
        try:
            action()
        except SafetyViolation as exc:
            recorded = self.enforcer.violations[violations_before:]
            violation = recorded[-1] if recorded else None
            policy = self.enforcer.policy.name
            raise ToolError(
                f"REFUSED by safety policy '{policy}': {exc}. "
                "The robot did not move. Choose a different target."
                + _next_step(violation),
                structured=_refusal_content(policy, violation),
            ) from exc
        return self.enforcer.interventions[before:]

    # -- tools ---------------------------------------------------------

    def _robot_status(self, args: dict[str, Any]) -> dict[str, Any]:
        status = {
            "robot_uri": self.robot_uri,
            "robot_id": getattr(self.robot, "robot_id", None),
            **self._position_fields(),
            "heading_rad": self._heading(),
            "health": self.enforcer.get_health(),
            "safety_policy": self._policy_summary(),
        }
        if self.places:
            status["places"] = {name: {"x": x, "y": y} for name, (x, y) in self.places.items()}
        # ros2:// falls back to /odom when there is no map-to-base transform;
        # a caller reading zones in map needs to know which one this is.
        frame = getattr(getattr(self.robot, "_adapter", None), "position_frame", None)
        if isinstance(frame, str):
            status["position_frame"] = frame
        return status

    def _list_capabilities(self, args: dict[str, Any]) -> dict[str, Any]:
        caps = self.robot.capabilities()
        return {
            "robot_id": caps.robot_id,
            "name": caps.name,
            "capabilities": [
                {
                    "name": c.name,
                    "type": getattr(c.capability_type, "value", str(c.capability_type)),
                    "parameters": c.parameters,
                    "description": c.description,
                }
                for c in caps.capabilities
            ],
            "sensors": [
                {"id": s.sensor_id, "type": getattr(s.sensor_type, "value", str(s.sensor_type))}
                for s in caps.sensors
            ],
        }

    def _move_to(self, args: dict[str, Any]) -> dict[str, Any]:
        x, y, place = self.move_target(args)
        speed = _move_speed(args)
        moves_before = getattr(self.enforcer, "moves_sent", 0)
        interventions = self._guarded(lambda: self.enforcer.move(x=x, y=y, speed=speed))
        requested: dict[str, Any] = {"x": x, "y": y, "speed": speed}
        if place is not None:
            requested = {"place": place, **requested}
        result: dict[str, Any] = {
            "status": "moved",
            "requested": requested,
            **self._position_fields(),
            "safety_interventions": interventions,
        }
        result.update(self.speed_notes(moves_before))
        result.update(self.arrival_fields(moves_before))
        return result

    def rotate_available(self) -> bool:
        """False when the adapter keeps the base no-op rotate (ros2://, for one)."""
        from apyrobo.core.adapters import CapabilityAdapter

        adapter = getattr(self.robot, "_adapter", None)
        if not isinstance(adapter, CapabilityAdapter):
            return True
        return getattr(type(adapter), "rotate", None) is not CapabilityAdapter.rotate

    def _rotate(self, args: dict[str, Any]) -> dict[str, Any]:
        angle = _num(args, "angle_rad")
        speed = _turn_speed(args)
        if not self.rotate_available():
            adapter = type(getattr(self.robot, "_adapter", None)).__name__
            raise ToolError(
                f"rotate is not available on this robot: {adapter} cannot turn in "
                "place, so nothing was sent and the robot did not move. Use move_to; "
                "the robot turns as it drives."
            )
        interventions = self._guarded(lambda: self.enforcer.rotate(angle_rad=angle, speed=speed))
        return {
            "status": "rotated",
            "heading_rad": self._heading(),
            "safety_interventions": interventions,
        }

    def _stop(self, args: dict[str, Any]) -> dict[str, Any]:
        self.enforcer.stop()
        if self.stop_pending():
            return {
                "status": "stop_not_confirmed",
                "stop_note": STOP_NOT_CONFIRMED,
                **self._position_fields(),
            }
        return {"status": "stopped", **self._position_fields()}

    def stop_pending(self) -> bool:
        """True when the adapter reports a stop the robot has not confirmed.

        An adapter that does not report ``stop_pending``, or whose health cannot
        be read, counts as stopped: a failed read must not turn a stop into an
        error.
        """
        deadline = time.monotonic() + STOP_CONFIRM_S
        while True:
            try:
                pending = self.enforcer.get_health().get("stop_pending") is True
            except Exception as exc:
                logger.warning("MCP: could not read the robot's health after a stop: %s", exc)
                return False
            if not pending or time.monotonic() >= deadline:
                return pending
            time.sleep(STOP_CONFIRM_POLL_S)

    def _rule_planner_text(self, task: str) -> str:
        """Rewrite a task so the rule planner reads the coordinates it holds."""
        from apyrobo.skills.agent import RuleBasedProvider

        text = _rule_coordinates_text(task)
        # "deliver to (5, 1)" names one place: the pickup is where the robot is.
        if RuleBasedProvider.one_place_delivery(text):
            try:
                here = self._position()
            except Exception as exc:  # a fleet has no one position
                logger.warning("Cannot read where the robot is for %r: %s", task, exc)
                here = {"x": math.nan, "y": math.nan}
            # Without a position the task stays as sent, and _check_plan refuses it.
            if math.isfinite(here["x"]) and math.isfinite(here["y"]):
                text = f"from ({here['x']:.6f}, {here['y']:.6f}) {text}"
        # The coordinates text drops a speed so it is not read as a target;
        # hand each one back to the planner in the form it reads as a speed.
        for found in RuleBasedProvider._SPEED.finditer(task.lower()):
            if found.group(2) is None and found.group(4) is None:
                number = found.group(1) if found.group(1) is not None else found.group(3)
            else:
                # A speed in another unit goes back already in m/s.
                number = f"{RuleBasedProvider.speed_of(found):.6f}".rstrip("0").rstrip(".")
            text = f"{text} at speed {number}"
        return text

    def _plan(self, task: str) -> tuple[Any, dict[str, Any]]:
        text = task
        named: NamedTask | None = None
        if self._rule_planner():
            from apyrobo.skills.agent import RuleBasedProvider

            # "head to the kitchen", "return to (0, 0)": the same drive as "go to".
            text = RuleBasedProvider.drive_request(task)
            if self.places:
                named = resolve_places(text, self.places)
                if not named.unclear:
                    text = named.text
            text = self._rule_planner_text(text)
        # Unchecked: _check_plan below is the check Agent.plan would run.
        from apyrobo.skills.agent import Agent

        if isinstance(self.agent, Agent):
            graph = self.agent.plan(text, self.robot, check=False)
        else:
            graph = self.agent.plan(text, self.robot)
        graph, plan = self._check_plan(task, text, graph)
        if named is not None:
            self._check_places(plan, named)
        return graph, plan

    def _check_places(self, plan: dict[str, Any], named: NamedTask) -> None:
        """Refuse a task whose place names were read only in part; say which are known."""
        from apyrobo.skills.agent import RuleBasedProvider

        if named.unclear:
            # A negation or a condition has its own, more useful answer.
            if RuleBasedProvider.cannot_read(plan["task"]) is None:
                plan.update(
                    steps=[], confidence=0.0, can_proceed=False,
                    reason=f"{_PLACE_UNCLEAR} {known_places_text(self.places)}",
                )
        elif plan.get("reason") in (_NO_TARGET, _NOT_UNDERSTOOD):
            plan["reason"] = f"{plan['reason']} {known_places_text(self.places)}"
        elif named.used and not plan.get("reason"):
            plan["places"] = {name: {"x": x, "y": y} for name, (x, y) in named.used.items()}

    def _check_plan(self, task: str, text: str, graph: Any) -> tuple[Any, dict[str, Any]]:
        """Describe a plan, refused with a reason when the rule planner misread it."""
        from apyrobo.safety.confidence import ConfidenceEstimator
        from apyrobo.skills.agent import RuleBasedProvider

        steps = [
            {
                "skill_id": s.skill_id,
                "name": s.name,
                "parameters": graph.get_parameters(s.skill_id),
            }
            for s in graph.get_execution_order()
        ]
        report = ConfidenceEstimator().assess(graph, self.robot)
        plan = {
            "task": task,
            "steps": steps,
            "confidence": round(float(report.confidence), 3),
            "risk_level": getattr(report.risk_level, "value", str(report.risk_level)),
            "can_proceed": bool(report.can_proceed),
        }
        if isinstance(getattr(self.agent, "planned_by", None), RuleBasedProvider):
            # The task as sent first: rewriting it drops a speed, and with it
            # the sign that the speed was not a number it could read.
            unreadable = RuleBasedProvider.cannot_read(task) or RuleBasedProvider.cannot_read(text)
            if unreadable is not None:
                plan.update(steps=[], confidence=0.0, can_proceed=False, reason=unreadable)
                return graph, plan
            # It drives to one place per step and keeps one coordinate for each:
            # every place the task names must be a step's target, or the rest
            # would be dropped with no word.
            named = RuleBasedProvider._extract_coordinates(_rule_coordinates_text(text))
            distinct = {(c["x"], c["y"]) for c in named}
            if len(distinct) > 1:
                driven = {
                    (
                        float(s["parameters"].get("x", 0.0)),
                        float(s["parameters"].get("y", 0.0)),
                    )
                    for s in steps
                    if s["skill_id"].startswith("navigate_to")
                }
                if not distinct <= driven:
                    plan.update(
                        steps=[], confidence=0.0, can_proceed=False, reason=_MANY_TARGETS
                    )
                    return graph, plan
            # "pick up the package at (1, 2)" and "bring the box from (1, 2)" name
            # the pick-up: the delivery template picked up where the robot stood
            # and drove the load to (1, 2). One place still clearly the drop-off
            # here means the robot's own position was not filled in.
            one_place = RuleBasedProvider.one_place_delivery(_rule_coordinates_text(text))
            if one_place is not None and any(
                step["skill_id"].startswith("place_object") for step in steps
            ):
                reason = _NO_PICK_UP if one_place else _WHICH_END
                plan.update(steps=[], confidence=0.0, can_proceed=False, reason=reason)
                return graph, plan
            # "deliver the package to (5, 1) from (1, 1)" picked up at (5, 1),
            # dropped off at (1, 1) and reported completed.
            if any(
                step["skill_id"].startswith("place_object") for step in steps
            ) and RuleBasedProvider.pick_up_not_first(_rule_coordinates_text(text)):
                plan.update(
                    steps=[], confidence=0.0, can_proceed=False, reason=_PICK_UP_NOT_FIRST
                )
                return graph, plan
            # It plans one turn, or drives, never both: a second turn, a repeat
            # or a turn next to a drive would be dropped with no word.
            lowered = text.lower()
            if RuleBasedProvider._TURN_WORD.search(lowered):
                ids = [step["skill_id"].rsplit("_", 1)[0] for step in steps]
                if (
                    "navigate_to" in ids
                    or len(RuleBasedProvider._ANGLE.findall(lowered)) > 1
                    or len(RuleBasedProvider._TURN_WORD.findall(lowered)) > 1
                    or _REPEAT_WORD.search(lowered)
                ):
                    plan.update(
                        steps=[], confidence=0.0, can_proceed=False, reason=_MANY_MOTIONS
                    )
                    return graph, plan
                # One turn, one way: with both directions named it would
                # pick one and drop the other with no word.
                if len(RuleBasedProvider.turn_directions(lowered)) > 1:
                    plan.update(
                        steps=[], confidence=0.0, can_proceed=False, reason=_TWO_DIRECTIONS
                    )
                    return graph, plan
            # Its last resort is a status report: for a task that did not ask
            # for one, that would end in "completed" with nothing done.
            ids = [step["skill_id"].rsplit("_", 1)[0] for step in steps]
            # It plans the first kind of task it recognises: "go to (5, 3) then
            # pick up the box" planned the drive alone, dropped the pick-up with
            # no word and reported completed.
            if (
                "navigate_to" in ids
                and "pick_object" not in ids
                and RuleBasedProvider.is_pick_ask(text)
            ):
                plan.update(
                    steps=[], confidence=0.0, can_proceed=False, reason=_DROPPED_PICK
                )
                return graph, plan
            # "go to (1, 1) and come back" planned the drive out alone, dropped
            # the way back with no word and reported completed.
            if "navigate_to" in ids and RuleBasedProvider.drops_return_leg(text):
                plan.update(
                    steps=[], confidence=0.0, can_proceed=False, reason=_DROPPED_RETURN
                )
                return graph, plan
            # "go to (1, 1) then wait 5 seconds" and "go to (1, 1) and take a
            # photo" planned the drive alone, dropped the rest with no word and
            # reported completed.
            if "navigate_to" in ids and RuleBasedProvider.dropped_action_after_drive(
                _rule_coordinates_text(text)
            ):
                plan.update(
                    steps=[], confidence=0.0, can_proceed=False, reason=_DROPPED_ACTION
                )
                return graph, plan
            if ids == ["report_status"] and not RuleBasedProvider.is_status_ask(text):
                turn = RuleBasedProvider._TURN_WORD.search(text.lower())
                reason = _NO_ANGLE if turn else _NOT_UNDERSTOOD
                plan.update(steps=[], confidence=0.0, can_proceed=False, reason=reason)
                return graph, plan
            # A turn must be the one the task stated, never the 0 rad default.
            if "rotate" in ids and RuleBasedProvider.extract_angle(text) is None:
                plan.update(steps=[], confidence=0.0, can_proceed=False, reason=_NO_ANGLE)
                return graph, plan
            if "rotate" in ids and not self.rotate_available():
                plan.update(
                    steps=[], confidence=0.0, can_proceed=False,
                    reason=(
                        f"Not planned: {self.robot_uri} cannot turn in place, so the "
                        "robot will not report a turn it did not make."
                    ),
                )
                return graph, plan
            # A speed applies to drives only: a turn or a status report would
            # drop it with no word.
            if RuleBasedProvider.extract_speed(text) is not None and not any(
                step["skill_id"].startswith("navigate_to") for step in steps
            ):
                plan.update(steps=[], confidence=0.0, can_proceed=False, reason=_SPEED_NO_DRIVE)
                return graph, plan
            # A plan from the rule planner: its templates hold placeholder
            # targets, so every drive must go to a point the task named.
            for step in steps:
                if step["skill_id"].startswith("navigate_to"):
                    target = {
                        "x": float(step["parameters"].get("x", 0.0)),
                        "y": float(step["parameters"].get("y", 0.0)),
                    }
                    if target not in named:
                        plan.update(
                            steps=[], confidence=0.0, can_proceed=False, reason=_NO_TARGET
                        )
                        return graph, plan
            # Last, for every wording no check above has an answer for: a word
            # the plan made no use of ("pretend to go to (1, 1)", "... twice").
            word = RuleBasedProvider.unread_word(text, ids)
            if word is not None:
                plan.update(
                    steps=[], confidence=0.0, can_proceed=False,
                    reason=RuleBasedProvider.unread_reason(word),
                )
        return graph, plan

    def _llm_failed_hint(self, plan: dict[str, Any]) -> None:
        """Say the LLM failed in a refusal that would tell a model to start it.

        With --provider llm and a failing LLM (a wrong API key, no network), the
        rule planner answers instead, and its refusal ended "or start the server
        with --provider llm", though the server was started that way; the LLM's
        error was only in a warning on stderr, which the model never sees.
        """
        from apyrobo.skills.agent import fallback_hint

        reason = plan.get("reason")
        hint = fallback_hint(self.agent)
        if not reason or not hint or _START_WITH_LLM not in reason:
            return
        plan["reason"] = reason.replace(_START_WITH_LLM, f". {hint}.")

    def _plan_task(self, args: dict[str, Any]) -> dict[str, Any]:
        _, plan = self._plan(_str(args, "task"))
        self._llm_failed_hint(plan)
        if plan.get("can_proceed") and not plan.get("reason"):
            refused = self._plan_refusal_detail(plan["steps"])
            if refused is not None:
                plan.update(can_proceed=False, reason=refused[0])
                if refused[1] is not None:
                    # The code execute_task's refusal carries, so a model can
                    # branch on it before running anything.
                    plan["refusal"] = refused[1]
        if plan.get("reason"):
            # A plan that would be refused is not low risk, whatever the
            # planner's confidence was.
            plan["risk_level"] = "high"
        notes = self._speed_notes(plan["steps"])
        if notes:
            plan["speed_notes"] = notes
        if plan.get("can_proceed") and not plan.get("reason"):
            estimate = self._duration_estimate(plan["steps"])
            if estimate is not None:
                plan["duration_estimate"] = estimate
        return plan

    def _drive_speed(self, speed: Any) -> float:
        """The speed in m/s the enforcer lets a drive asked for at *speed* run at."""
        limit = float(self.enforcer.policy.max_speed)
        if speed:
            return min(float(speed), limit)
        # No speed: the adapter's default within the limit, else the limit,
        # as SafetyEnforcer.move does.
        default = getattr(self.robot, "default_speed", None)
        if isinstance(default, bool) or not isinstance(default, (int, float)):
            return limit
        if not math.isfinite(default) or default <= 0:
            return limit
        return min(float(default), limit)

    def _duration_estimate(self, steps: list[dict[str, Any]]) -> dict[str, Any] | None:
        """How long the drives in *steps* would take, or why there is no estimate.

        None for a plan with no drive. An estimate is the straight-line
        distance of each drive divided by the speed the policy lets it run at.
        """
        drives = [
            (number, step)
            for number, step in enumerate(steps, start=1)
            if step["skill_id"].startswith("navigate_to")
        ]
        if not drives:
            return None
        own_route = getattr(self.robot, "plans_own_path", False) is True
        if own_route or not self.speed_limit_applies():
            why = []
            if own_route:
                why.append("the robot plans its own route")
            if not self.speed_limit_applies():
                why.append("picks its own speed")
            return {
                "estimated_seconds": None,
                "note": (
                    f"No estimate on {self.robot_uri}: "
                    + " and ".join(why)
                    + " (on ros2:// Nav2's planner and controller decide), so a "
                    "straight-line time would be wrong."
                ),
            }
        fields = self._position_fields()
        here = fields["position"]
        if here is None:
            return {"estimated_seconds": None, "note": f"No estimate. {fields['position_note']}"}
        start = (here["x"], here["y"])
        rows = []
        total = 0.0
        for number, step in drives:
            params = step["parameters"]
            target = (float(params.get("x", 0.0)), float(params.get("y", 0.0)))
            distance = math.hypot(target[0] - start[0], target[1] - start[1])
            speed = self._drive_speed(params.get("speed"))
            seconds = distance / speed
            total += seconds
            rows.append(
                {
                    "step": number,
                    "distance_m": round(distance, 2),
                    "speed_m_s": speed,
                    "estimated_seconds": round(seconds, 1),
                }
            )
            start = target
        estimate: dict[str, Any] = {
            "estimated_seconds": round(total, 1),
            "drives": rows,
            "note": (
                "An estimate: the straight-line distance of each drive divided by "
                "the speed the policy lets it run at. It counts the drives only and "
                "leaves out speeding up, slowing down, turning and anything in the way."
            ),
        }
        limit = self.max_move_seconds
        if limit is not None and total > limit:
            estimate["stopped_at_seconds"] = limit
            estimate["note"] += (
                f" execute_task would be stopped at the --max-move-seconds limit "
                f"of {limit:g} s, so the robot would stop before the plan ends."
            )
        return estimate

    def _speed_notes(self, steps: list[dict[str, Any]]) -> list[str]:
        """Say which drives will not run at the speed the plan shows."""
        notes = []
        for number, step in enumerate(steps, start=1):
            if not step["skill_id"].startswith("navigate_to"):
                continue
            speed = step["parameters"].get("speed")
            speed = float(speed) if speed is not None else None
            if not self.speed_limit_applies() or (
                speed is not None and speed > self.enforcer.policy.max_speed
            ):
                notes.append(f"Step {number} drives at {self._drive_speed_text(speed)}.")
        return notes

    def _plan_refusal_detail(
        self,
        steps: list[dict[str, Any]],
        tail: str = "Nothing was moved; execute_task would be refused at this step.",
    ) -> tuple[str, dict[str, Any] | None] | None:
        """The refusal the first drive in *steps* would get, checked without
        moving: its text and its structuredContent, or None.

        The structured side is the same as a refused ``execute_task`` run
        carries (code, policy, violation, step, steps_completed=0,
        steps_total); None on an enforcer that offers no ``move_violation``.
        """
        check = getattr(self.enforcer, "move_problem", None)
        if check is None:
            return None
        detail = getattr(self.enforcer, "move_violation", None)
        start: tuple[float, float] | None = None
        for number, step in enumerate(steps, start=1):
            if not step["skill_id"].startswith("navigate_to"):
                continue
            x = float(step["parameters"].get("x", 0.0))
            y = float(step["parameters"].get("y", 0.0))
            problem = check(x, y, start)
            if problem is not None:
                policy = self.enforcer.policy.name
                violation = detail(x, y, start) if callable(detail) else None
                text = (
                    f"REFUSED by safety policy '{policy}' at step "
                    f"{number}: {problem}. {tail} Choose a different target."
                    + _next_step(violation if isinstance(violation, dict) else None)
                )
                structured = None
                if isinstance(violation, dict):
                    structured = _refusal_content(policy, violation)
                    structured.update(step=number, steps_completed=0, steps_total=len(steps))
                return text, structured
            start = (x, y)
        return None

    def _execute_task(self, args: dict[str, Any]) -> dict[str, Any]:
        from apyrobo.skills.executor import SkillExecutor

        task = _str(args, "task")
        approved, self.approved_plan = self.approved_plan, None
        if approved is not None and approved[0] == task:
            # The user said yes to this plan: run it, never a new one.
            graph, plan = approved[1], approved[2]
        else:
            graph, plan = self._plan(task)
            self._llm_failed_hint(plan)
        if plan.get("reason"):
            raise ToolError(plan["reason"])
        if not plan["steps"]:
            raise ToolError("The planner produced no steps for this task.")
        v_before = len(self.enforcer.violations)
        i_before = len(self.enforcer.interventions)
        moves_before = getattr(self.enforcer, "moves_sent", 0)
        trips_before = getattr(self.enforcer, "drive_time_trips", 0)

        def abort_reason() -> str | None:
            if self.stop_reason:
                return self.stop_reason
            if getattr(self.enforcer, "drive_time_trips", 0) != trips_before:
                return (
                    "The drive-time zone check stopped the robot, so the remaining "
                    "steps did not run."
                )
            return None

        executor = SkillExecutor(self.enforcer, abort_reason=abort_reason)
        result = executor.execute_graph(graph)
        status = getattr(result.status, "value", str(result.status))
        refusals = self.enforcer.violations[v_before:]
        outcome = {
            "status": status,
            "steps_completed": result.steps_completed,
            "steps_total": len(plan["steps"]),
            "plan": plan["steps"],
            **self._position_fields(),
            "safety_interventions": self.enforcer.interventions[i_before:],
        }
        outcome.update(self.speed_notes(moves_before))
        outcome.update(self.arrival_fields(moves_before))
        if status != "completed":
            reason = getattr(result, "error", None) or "execution failed"
            structured = None
            if refusals:
                refusal = refusals[-1]
                policy = self.enforcer.policy.name
                step = result.steps_completed + 1
                still = "The robot did not move. " if not result.steps_completed else ""
                reason = (
                    f"REFUSED by safety policy '{policy}' at step "
                    f"{step}: "
                    f"{refusal.get('message', refusal.get('type'))}. "
                    f"{still}Choose a different target."
                    + _next_step(refusal)
                )
                outcome["refusal"] = refusal
                structured = _refusal_content(policy, refusal)
                structured.update(
                    step=step,
                    steps_completed=result.steps_completed,
                    steps_total=len(plan["steps"]),
                )
            outcome["error"] = reason
            raise ToolError(
                f"{reason}\n\n{json.dumps(_jsonable(outcome), indent=2)}",
                structured=structured,
            )
        return outcome

    def _safety_report(self, args: dict[str, Any]) -> dict[str, Any]:
        return {
            "safety_policy": self._policy_summary(),
            "interventions": self.enforcer.interventions,
            "violations": self.enforcer.violations,
        }


class MCPServer:
    """A minimal MCP server over newline-delimited JSON-RPC on stdio.

    Implements the parts of the protocol a tools-only server needs. Legacy
    clients (2025-11-25 and earlier) use ``initialize``, ``ping``,
    ``tools/list`` and ``tools/call``. Modern clients (2026-07-28) send no
    handshake: each request carries its protocol version in ``params._meta``,
    and the server answers ``server/discover``, ``tools/list`` and
    ``tools/call`` statelessly.
    """

    def __init__(
        self,
        toolbox: RobotToolbox,
        *,
        confirm_moves: bool = False,
        audit_log: AuditLog | None = None,
        max_move_seconds: float | None = None,
    ) -> None:
        self.toolbox = toolbox
        # --max-move-seconds: a motion call still running after this long is
        # stopped like a stop request, so a move cannot outlast a lost model
        # link by more than this. None means no limit.
        self.max_move_seconds = max_move_seconds
        toolbox.max_move_seconds = max_move_seconds
        self.audit_log = audit_log
        self.protocol_version = SUPPORTED_PROTOCOL_VERSIONS[0]
        self.confirm_moves = confirm_moves
        # Seals the requestState of a confirmation round trip, so a client
        # cannot confirm one move and then send different arguments.
        self._state_key = secrets.token_bytes(32)
        # requestStates already answered, with the time they were issued: a
        # yes runs its move once, and a resend of the same state is refused
        # until it would have expired anyway.
        self._spent_states: dict[str, int] = {}
        # execute_task plans shown in a question, by its requestState, so a
        # yes runs the plan the user saw and the planner runs once.
        self._asked_plans: dict[str, tuple[str, Any, dict[str, Any]]] = {}
        # Capabilities the client declared in initialize (legacy sessions).
        self._client_caps: dict[str, Any] = {}
        # Set by serve(): the stdio channel used to send a legacy client an
        # elicitation/create request in the middle of a tools/call.
        self._lines: Iterator[str] | None = None
        self._out: IO[str] | None = None
        self._backlog: deque[Any] = deque()
        self._elicit_seq = 0
        # Plain flags, not locks: client_lost() also runs in a signal handler.
        self.client_gone = False
        self._motion_running = False
        self._halting = False
        self._halter: threading.Thread | None = None
        self._reader: threading.Thread | None = None
        self._client_stdin: IO[str] | None = None
        # A stop or cancel during a move. The stdin thread reads them while
        # the serving loop is blocked in the move, so it starts the stop; the
        # line is queued as usual, so a stop still gets its reply in turn.
        self._motion_seq = 0
        self._running_id: Any = None
        self._interrupted: str | None = None
        self._queue_lock = threading.Lock()
        # Stop calls read from stdin but not served yet. A motion call reached
        # while one is waiting was sent before that stop, so it must not start.
        self._stops_waiting = 0
        # When each of those stops was read, oldest first, for the audit log:
        # its line is written only after the interrupted move has returned.
        self._stop_times: deque[str] = deque()
        self._stop_received: str | None = None  # the stop call served now
        self._move_stop_received: str | None = None  # the stop that ended the move
        # Motion calls read but not served yet, and which of them were cancelled.
        self._unserved_motions: set[Any] = set()
        self._cancelled_unserved: set[Any] = set()
        # A robot_status read during a move runs on its own thread, one at a
        # time: an adapter that blocks must not hold up a stop behind it.
        self._status_thread: threading.Thread | None = None
        self._status_running = False
        self._write_lock = threading.Lock()
        # notifications/progress during a motion call, for a request that
        # carries a progressToken. Its own thread: it never touches the stop.
        self.progress_interval = PROGRESS_INTERVAL_S
        # (call id, progress count) of a call the user just confirmed, so its
        # move reports carry on from the reports sent while it waited.
        self._confirmed_progress: tuple[Any, list[int]] | None = None

    # -- dispatch ------------------------------------------------------

    def handle(self, message: Any) -> dict[str, Any] | None:
        """Handle one decoded JSON-RPC message; return the response or None."""
        if self._cancelled_while_queued(message):
            return None
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return _error(None, INVALID_REQUEST, "Invalid JSON-RPC 2.0 message")
        method = message.get("method")
        msg_id = message.get("id")
        is_notification = "id" not in message
        if not isinstance(method, str):
            # A response from the client (we never send requests) — ignore.
            return (
                None
                if "result" in message or "error" in message
                else _error(msg_id, INVALID_REQUEST, "Missing method")
            )
        params = message.get("params") or {}
        if not isinstance(params, dict):
            return (
                None
                if is_notification
                else _error(msg_id, INVALID_PARAMS, "params must be an object")
            )

        if is_notification:
            # notifications/initialized, notifications/cancelled, … need no reply.
            return None

        meta = params.get("_meta")
        if method != "initialize" and (
            method == "server/discover"
            or (isinstance(meta, dict) and META_PROTOCOL_VERSION in meta)
        ):
            return self._handle_modern(msg_id, method, params)

        try:
            if method == "initialize":
                result = self._initialize(params)
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.toolbox.list_tools()}
            elif method == "tools/call":
                gate = self._legacy_confirm(msg_id, params)
                if gate is not None:
                    self._audit_gate(params, gate)
                    return gate
                return self._tools_call(msg_id, params)
            else:
                return _error(msg_id, METHOD_NOT_FOUND, f"Method not found: {method}")
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("MCP: internal error in %s", method)
            return _error(msg_id, INTERNAL_ERROR, str(exc))
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    def _handle_modern(self, msg_id: Any, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Serve one stateless (2026-07-28) request."""
        meta = params.get("_meta")
        if not isinstance(meta, dict) or META_PROTOCOL_VERSION not in meta:
            return _error(msg_id, INVALID_PARAMS, f"Missing _meta[{META_PROTOCOL_VERSION!r}]")
        requested = meta[META_PROTOCOL_VERSION]
        if requested not in MODERN_PROTOCOL_VERSIONS:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {
                    "code": UNSUPPORTED_PROTOCOL_VERSION,
                    "message": "Unsupported protocol version",
                    "data": {"supported": list(MODERN_PROTOCOL_VERSIONS), "requested": requested},
                },
            }
        if not isinstance(meta.get(META_CLIENT_CAPABILITIES), dict):
            return _error(msg_id, INVALID_PARAMS, f"Missing _meta[{META_CLIENT_CAPABILITIES!r}]")

        try:
            if method == "server/discover":
                result: dict[str, Any] = {
                    "supportedVersions": list(MODERN_PROTOCOL_VERSIONS),
                    "capabilities": {"tools": {"listChanged": False}},
                    "instructions": self.instructions(),
                    "ttlMs": LIST_TTL_MS,
                    "cacheScope": "public",
                }
            elif method == "tools/list":
                result = {
                    "tools": self.toolbox.list_tools(),
                    "ttlMs": LIST_TTL_MS,
                    "cacheScope": "public",
                }
            elif method == "tools/call":
                gate = self._confirm_gate(msg_id, params, meta[META_CLIENT_CAPABILITIES])
                if gate is not None:
                    self._audit_gate(params, gate)
                if gate is not None and "error" in gate:
                    return gate
                if gate is not None:
                    result = gate["result"]
                    if result.get("resultType") == "input_required":
                        result["_meta"] = {META_SERVER_INFO: _server_info()}
                        return {"jsonrpc": "2.0", "id": msg_id, "result": result}
                else:
                    response = self._tools_call(msg_id, params)
                    if response is None or "error" in response:
                        return response
                    result = response["result"]
            else:
                return _error(msg_id, METHOD_NOT_FOUND, f"Method not found: {method}")
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("MCP: internal error in %s", method)
            return _error(msg_id, INTERNAL_ERROR, str(exc))
        result["resultType"] = "complete"
        result["_meta"] = {META_SERVER_INFO: _server_info()}
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    # -- --audit-log -------------------------------------------------------

    def _audit(
        self,
        name: Any,
        arguments: dict[str, Any],
        decision: str,
        *,
        enforced_speed: float | None = None,
        detail: str | None = None,
        not_started: bool = False,
    ) -> None:
        """Write one audit line; raises when it cannot be written.

        *not_started*: the call was turned away before its ``started`` line,
        so this line closes no earlier move (``apyrobo mcp audit verify``).
        """
        if self.audit_log is None:
            return
        entry: dict[str, Any] = {
            "time": _utc_now(),
            "tool": name,
            "arguments": arguments,
            "decision": decision,
            "enforced_speed": enforced_speed,
            "policy": self.toolbox.enforcer.policy.name,
        }
        if decision == "stopped":
            entry["stop_received"] = self._move_stop_received
        elif name == "stop" and decision != "client_lost":  # nobody sent that one
            entry["stop_received"] = self._stop_received
        target = self._place_target(name, arguments)
        if target is not None:
            entry["place"] = target
        if detail:
            entry["detail"] = detail[:AUDIT_DETAIL_CHARS]
        if not_started:
            entry["not_started"] = True
        self.audit_log.record(entry)

    def _place_target(self, name: Any, arguments: dict[str, Any]) -> dict[str, Any] | None:
        """The named place a move_to call drives to, with its coordinates, or None."""
        if name != "move_to" or not isinstance(arguments, dict) or "place" not in arguments:
            return None
        try:
            x, y, place = self.toolbox.move_target(arguments)
        except ToolError:
            return None
        if place is None:
            return None
        return {"name": place, "x": x, "y": y}

    def _audit_after(self, *args: Any, **kwargs: Any) -> None:
        """Write an audit line when nothing is left to refuse.

        The call has already run or never will, so a failure can only be
        reported. The next motion command fails to write too, and is refused.
        """
        try:
            self._audit(*args, **kwargs)
        except OSError as exc:
            logger.error("MCP: could not write the audit log: %s", exc)

    def _audit_gate(self, params: dict[str, Any], gate: dict[str, Any]) -> None:
        """Log a motion command that --confirm-moves stopped from running."""
        result = gate.get("result") or {}
        if self.audit_log is None or result.get("resultType") == "input_required":
            return
        arguments = params.get("arguments")
        self._audit_after(
            params.get("name"),
            arguments if isinstance(arguments, dict) else {},
            "declined" if result.get("isError") is False else "refused",
            not_started=True,
        )

    def _audit_result(
        self,
        name: str,
        arguments: dict[str, Any],
        text: str,
        is_error: bool,
        before: tuple[int, ...],
    ) -> None:
        """Log how a tool call ended.

        *before*: violations, interventions and moves sent at its start.
        """
        enforcer = self.toolbox.enforcer
        clamped = any("enforced" in i for i in enforcer.interventions[before[1]:])
        if text.startswith("REFUSED") or len(enforcer.violations) > before[0]:
            self._audit_after(name, arguments, "refused", detail=text)
        elif is_error:
            self._audit_after(name, arguments, "failed", detail=text)
        elif name == "stop" and STOP_NOT_CONFIRMED in text:
            self._audit_after(name, arguments, "not_confirmed", detail=STOP_NOT_CONFIRMED)
        elif self.toolbox._drove_unlimited(before[2]):
            # Through Nav2 no speed reaches the robot, so nothing was clamped.
            self._audit_after(name, arguments, "not_limited", detail=SPEED_NOT_APPLIED)
        else:
            note = self.toolbox.speed_notes(before[2]).get("speed_note")
            self._audit_after(
                name, arguments, "clamped" if clamped else "ran",
                enforced_speed=enforcer.last_speed,
                detail=note,
            )

    # -- --confirm-moves ---------------------------------------------------

    def _seal(
        self, name: str, arguments: dict[str, Any], issued: int, nonce: str | None = None
    ) -> str:
        # The nonce makes each question's state unique, so two questions about
        # the same move in the same second can each be answered once.
        if nonce is None:
            nonce = secrets.token_hex(8)
        body = json.dumps(
            {"tool": name, "arguments": arguments, "issued": issued, "nonce": nonce},
            sort_keys=True, separators=(",", ":"),
        )
        mac = hmac.new(self._state_key, body.encode(), hashlib.sha256).hexdigest()
        return f"{issued}.{nonce}.{mac}"

    def _state_ok(self, state: Any, name: str, arguments: dict[str, Any]) -> bool:
        if not isinstance(state, str):
            return False
        parts = state.split(".")
        if len(parts) != 3 or not parts[0].isdigit():
            return False
        issued = int(parts[0])
        if not 0 <= time.time() - issued <= CONFIRM_TTL_S:
            return False
        if state in self._spent_states:
            return False
        return hmac.compare_digest(state, self._seal(name, arguments, issued, parts[1]))

    def _spend_state(self, state: str) -> None:
        """Mark an answered requestState used; forget ones past their TTL."""
        now = time.time()
        for old, issued in list(self._spent_states.items()):
            if now - issued > CONFIRM_TTL_S:
                del self._spent_states[old]
        for old in list(self._asked_plans):
            if now - int(old.split(".", 1)[0]) > CONFIRM_TTL_S:
                del self._asked_plans[old]
        self._spent_states[state] = int(state.split(".", 1)[0])

    def _confirm_gate(
        self, msg_id: Any, params: dict[str, Any], client_caps: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Ask the user to confirm a motion command (2026-07-28 clients).

        Returns None when the call may run, or a response to send instead:
        an ``input_required`` result carrying the confirmation request, a
        declined or refused tool result, or a JSON-RPC error.
        """
        name = params.get("name")
        if not self.confirm_moves or name not in MOTION_TOOLS:
            return None
        self.toolbox.approved_plan = None  # only a yes in this call sets it
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            return None  # _tools_call reports the bad arguments
        elicitation = client_caps.get("elicitation")
        if not isinstance(elicitation, dict) or (elicitation and "form" not in elicitation):
            return _tool_result(
                msg_id,
                "REFUSED: this server runs with --confirm-moves, so every motion command "
                "needs the user's confirmation, and this client does not support form "
                "elicitation. The robot did not move.",
                is_error=True,
            )
        responses = params.get("inputResponses")
        if responses is not None and name == "execute_task":
            # The answer to a question about a plan: run that plan, not a new one.
            state = params.get("requestState")
            planned = self._asked_plans.pop(state, None) if isinstance(state, str) else None
            if planned is None or not self._state_ok(state, name, arguments):
                return _error(
                    msg_id, INVALID_PARAMS,
                    "Invalid or expired requestState: call the tool again without "
                    "inputResponses to ask for a new confirmation",
                )
            self._spend_state(state)
            answer = responses.get(CONFIRM_INPUT_KEY) if isinstance(responses, dict) else None
            if isinstance(answer, dict) and answer.get("action") == "accept":
                self.toolbox.approved_plan = planned
                return None
            action = answer.get("action") if isinstance(answer, dict) else None
            return _declined(msg_id, name, action)
        try:
            prompt = self.toolbox.confirmation_prompt(name, arguments)
        except ToolError as exc:
            return _tool_result(msg_id, str(exc), is_error=True)
        if prompt is None:
            return self._refused_unasked(msg_id, name)

        if responses is None:
            state = self._seal(name, arguments, int(time.time()))
            if name == "execute_task" and self.toolbox.last_plan is not None:
                self._asked_plans[state] = self.toolbox.last_plan
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "resultType": "input_required",
                    "inputRequests": {
                        CONFIRM_INPUT_KEY: {
                            "method": "elicitation/create",
                            "params": {
                                "mode": "form",
                                "message": prompt,
                                "requestedSchema": {"type": "object", "properties": {}},
                            },
                        }
                    },
                    "requestState": state,
                },
            }
        if not self._state_ok(params.get("requestState"), name, arguments):
            return _error(
                msg_id, INVALID_PARAMS,
                "Invalid or expired requestState: call the tool again without "
                "inputResponses to ask for a new confirmation",
            )
        # Any answer uses the state up: a yes runs once, and a no cannot be
        # turned into a yes by resending the same state.
        self._spend_state(params["requestState"])
        answer = responses.get(CONFIRM_INPUT_KEY) if isinstance(responses, dict) else None
        if isinstance(answer, dict) and answer.get("action") == "accept":
            return None
        action = answer.get("action") if isinstance(answer, dict) else None
        return _declined(msg_id, name, action)

    def _refused_unasked(self, msg_id: Any, name: str) -> dict[str, Any] | None:
        """No question for a call the policy refuses anyway.

        A move or a task that cannot be planned is refused when it runs,
        before anything moves. A task whose plan the policy refuses is
        refused here, so its earlier steps never run without a yes, and so
        is a move whose route could not be checked, so it never runs
        without a yes when the next read works.
        """
        refusal = (
            self.toolbox.last_refusal if name in ("execute_task", "move_to") else None
        )
        if refusal is None:
            return None
        result = _tool_result(msg_id, refusal, is_error=True)
        structured = self.toolbox.last_refusal_structured
        if structured is not None and self.protocol_version >= STRUCTURED_CONTENT_SINCE:
            result["result"]["structuredContent"] = structured
        return result

    def _legacy_confirm(self, msg_id: Any, params: dict[str, Any]) -> dict[str, Any] | None:
        """Ask the user to confirm a motion command (initialize-era sessions).

        The server sends the client an ``elicitation/create`` request on the
        same stdio stream and waits for its answer before the tool runs.
        Returns None when the call may run, or the tool result to send instead.
        """
        name = params.get("name")
        if not self.confirm_moves or name not in MOTION_TOOLS:
            return None
        self.toolbox.approved_plan = None  # only a yes in this call sets it
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            return None  # _tools_call reports the bad arguments
        elicitation = self._client_caps.get("elicitation")
        if not isinstance(elicitation, dict) or (elicitation and "form" not in elicitation):
            return _tool_result(
                msg_id,
                "REFUSED: this server runs with --confirm-moves, so every motion command "
                "needs the user's confirmation, and this client did not declare form "
                "elicitation support. The robot did not move.",
                is_error=True,
            )
        if self._lines is None or self._out is None:
            return _tool_result(
                msg_id,
                "REFUSED: this server runs with --confirm-moves and has no channel to ask "
                "the user for confirmation. The robot did not move.",
                is_error=True,
            )
        try:
            prompt = self.toolbox.confirmation_prompt(name, arguments)
        except ToolError as exc:
            return _tool_result(msg_id, str(exc), is_error=True)
        if prompt is None:
            return self._refused_unasked(msg_id, name)
        planned = self.toolbox.last_plan if name == "execute_task" else None
        # A client that times out idle calls (Cursor: 60 s) would drop the
        # question while the user reads it; progress keeps the call alive.
        # The move's own reports continue the same count after a yes.
        waiting = threading.Event()
        counter = [0]
        self._start_progress(params, name, arguments, waiting, counter=counter, confirming=True)
        try:
            answer = self._elicit(msg_id, prompt)
        finally:
            with self._write_lock:
                waiting.set()
        action = answer.get("action") if isinstance(answer, dict) else None
        if action == "accept":
            self.toolbox.approved_plan = planned
            self._confirmed_progress = (msg_id, counter)
            return None
        return _declined(msg_id, name, action)

    def _elicit(self, call_id: Any, prompt: str) -> dict[str, Any] | None:
        """Send ``elicitation/create`` and wait for the client's answer.

        Requests that arrive meanwhile are kept and handled after this call
        (``ping`` is answered at once). Returns the elicitation result, a
        ``cancel`` action when the client cancels the tool call, or None when
        the client errors or closes the stream.
        """
        assert self._out is not None
        self._elicit_seq += 1
        request_id = f"apyrobo-confirm-{self._elicit_seq}"
        request_params: dict[str, Any] = {
            "message": prompt,
            "requestedSchema": {"type": "object", "properties": {}},
        }
        if self.protocol_version >= "2025-11-25":
            request_params["mode"] = "form"
        self._write(self._out, {
            "jsonrpc": "2.0", "id": request_id,
            "method": "elicitation/create", "params": request_params,
        })
        while True:
            message = self._next_message()
            if message is _EOF:
                return None
            if not isinstance(message, dict):
                self._backlog.append(message)
                continue
            method = message.get("method")
            if method is None and message.get("id") == request_id:
                result = message.get("result")
                return result if isinstance(result, dict) else None
            if method == "notifications/cancelled":
                cancelled = (message.get("params") or {}).get("requestId")
                if cancelled in (call_id, request_id):
                    return {"action": "cancel"}
                continue
            if method == "ping" and "id" in message:
                self._write(self._out, {"jsonrpc": "2.0", "id": message["id"], "result": {}})
                continue
            self._backlog.append(message)

    def _next_message(self) -> Any:
        """Next decoded message from stdin, or ``_EOF`` at end of input."""
        assert self._lines is not None and self._out is not None
        for line in self._lines:
            line = line.strip()
            if not line:
                continue
            try:
                return json.loads(line)
            except json.JSONDecodeError as exc:
                self._write(self._out, _error(None, PARSE_ERROR, f"Parse error: {exc}"))
        return _EOF

    def instructions(self) -> str:
        """The guidance sentences, the limits this server enforces, the named places."""
        text = f"{INSTRUCTIONS} {self.toolbox.limits_text(self.confirm_moves)}"
        places = self.toolbox.places_text()
        return f"{text} {places}" if places else text

    def _initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        caps = params.get("capabilities")
        self._client_caps = caps if isinstance(caps, dict) else {}
        requested = params.get("protocolVersion")
        if requested in SUPPORTED_PROTOCOL_VERSIONS:
            self.protocol_version = requested
        else:
            self.protocol_version = SUPPORTED_PROTOCOL_VERSIONS[0]
        return {
            "protocolVersion": self.protocol_version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": _server_info(),
            "instructions": self.instructions(),
        }

    def _tools_call(self, msg_id: Any, params: dict[str, Any]) -> dict[str, Any] | None:
        confirmed, self._confirmed_progress = self._confirmed_progress, None
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(name, str) or not self.toolbox.has_tool(name):
            return _error(msg_id, INVALID_PARAMS, self.toolbox.unknown_tool_text(name))
        if not isinstance(arguments, dict):
            return _error(msg_id, INVALID_PARAMS, "arguments must be an object")
        moves = name in MOTION_TOOLS
        if moves:
            self._settle_client()
        if moves:
            self._motion_seq += 1
            self._running_id = msg_id
            self._interrupted = None
            self._move_stop_received = None
            self.toolbox.stop_reason = None
        # In this order: _halt() stops repeating only when no motion is
        # running, and it starts after client_gone is set, so a move either
        # sees client_gone here or is stopped by _halt(). The same holds for
        # _stops_waiting and _read_stop(). Only motion calls touch the flag:
        # a status read can run here on its own thread during a move.
        if moves:
            self._motion_running = True
        if moves and (self.client_gone or self._stops_waiting):
            self._motion_running = False
            text = (
                f"REFUSED: the MCP client disconnected, so {name} did not run."
                if self.client_gone else
                f"REFUSED: a stop came in after this request, so {name} did not run."
            )
            self._audit_after(name, arguments, "refused", detail=text, not_started=True)
            return _tool_result(msg_id, text, is_error=True)
        audited = self.audit_log is not None and (moves or name == "stop")
        if audited:
            enforcer = self.toolbox.enforcer
            enforcer.last_speed = None
            before = (
                len(enforcer.violations),
                len(enforcer.interventions),
                getattr(enforcer, "moves_sent", 0),
            )
        if audited and moves:
            # Before the robot moves: no record, no motion, and a crash
            # during the move leaves a "started" line with no outcome.
            try:
                self._audit(name, arguments, "started")
            except OSError as exc:
                self._motion_running = False
                logger.error("MCP: could not write the audit log: %s", exc)
                return _tool_result(
                    msg_id,
                    f"REFUSED: could not write the audit log, so {name} did not run: {exc}",
                    is_error=True,
                )
        done = threading.Event()
        structured: dict[str, Any] | None = None
        timer: threading.Timer | None = None
        trips_before = getattr(self.toolbox.enforcer, "drive_time_trips", 0)
        if moves:
            counter = confirmed[1] if confirmed is not None and confirmed[0] == msg_id else None
            self._start_progress(params, name, arguments, done, counter=counter)
            timer = self._start_move_timer()
        try:
            payload = self.toolbox.call(name, arguments)
            text = json.dumps(_jsonable(payload), indent=2)
            is_error = False
        except ToolError as exc:
            text, is_error = str(exc), True
            structured = exc.structured
        except Exception as exc:
            logger.warning("MCP: tool %s failed: %s", name, exc)
            text, is_error = f"{type(exc).__name__}: {exc}", True
        finally:
            if timer is not None:
                timer.cancel()
            if moves:
                self._motion_running = False
                # Under the write lock: a progress notification already being
                # written goes out first, and none follows the reply.
                with self._write_lock:
                    done.set()
        interrupted = self._interrupted if moves else None
        trip = self._drive_time_trip(trips_before) if moves and interrupted is None else None
        if trip is not None:
            text, structured = self._drive_time_text(name, trip)
            is_error = True
            if audited:
                self._audit_after(name, arguments, "zone_stopped", detail=text)
                audited = False
        if interrupted is not None:
            text = self._interrupted_text(name, interrupted, text if is_error else None)
            self._audit_after(name, arguments, interrupted, detail=text)
            # The spec: a receiver should not answer a cancelled request.
            return None if interrupted == "cancelled" else _tool_result(
                msg_id, text, is_error=True
            )
        if audited:
            self._audit_result(name, arguments, text, is_error, before)
        result: dict[str, Any] = {"content": [{"type": "text", "text": text}], "isError": is_error}
        if structured is not None and self.protocol_version >= STRUCTURED_CONTENT_SINCE:
            result["structuredContent"] = structured
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    def _start_move_timer(self) -> threading.Timer | None:
        """Stop the motion call starting now if it outlasts --max-move-seconds."""
        if self.max_move_seconds is None:
            return None
        timer = threading.Timer(self.max_move_seconds, self._time_out, args=(self._motion_seq,))
        timer.name = "apyrobo-mcp-max-move"
        timer.daemon = True
        timer.start()
        return timer

    def _time_out(self, seq: int) -> None:
        if self._motion_running and self._motion_seq == seq and self._interrupted is None:
            self._interrupt("timed_out")

    def _start_progress(
        self,
        params: dict[str, Any],
        name: str,
        arguments: dict[str, Any],
        done: threading.Event,
        counter: list[int] | None = None,
        confirming: bool = False,
    ) -> None:
        """Report progress on this motion call if the client asked for it.

        ``counter`` holds the last progress value sent for this call, so the
        values keep increasing across the wait for a confirmation and the
        move. ``confirming`` reports the wait instead of the move.
        """
        meta = params.get("_meta")
        token = meta.get("progressToken") if isinstance(meta, dict) else None
        if isinstance(token, bool) or not isinstance(token, (str, int)):
            return
        out = self._out
        if out is None:
            return
        threading.Thread(
            target=self._report_progress,
            args=(out, token, name, arguments, done, counter if counter is not None else [0],
                  confirming),
            name="apyrobo-mcp-progress", daemon=True,
        ).start()

    def _report_progress(
        self,
        out: IO[str],
        token: str | int,
        name: str,
        arguments: dict[str, Any],
        done: threading.Event,
        counter: list[int],
        confirming: bool = False,
    ) -> None:
        """Send notifications/progress until the motion call returns.

        Reads the position only; a failed read or write ends the reports and
        nothing else. The client losing stdout is noticed by the stdin side.
        """
        started = time.monotonic()
        while not done.wait(self.progress_interval):
            elapsed = time.monotonic() - started
            if confirming:
                message = (
                    f"{name} waiting for your confirmation for {elapsed:.0f} s; "
                    "the robot has not moved"
                )
            else:
                message = self._progress_message(name, arguments, elapsed)
            try:
                with self._write_lock:
                    if done.is_set():
                        return
                    counter[0] += 1
                    notification = {
                        "jsonrpc": "2.0",
                        "method": "notifications/progress",
                        "params": {
                            "progressToken": token, "progress": counter[0], "message": message,
                        },
                    }
                    out.write(json.dumps(notification, separators=(",", ":")) + "\n")
                    out.flush()
            except (OSError, ValueError) as exc:
                logger.warning("MCP: could not send a progress notification: %s", exc)
                return

    def _progress_message(self, name: str, arguments: dict[str, Any], elapsed: float) -> str:
        text = f"{name} running for {elapsed:.0f} s"
        try:
            here = self.toolbox._position()
        except Exception:
            return text
        text += f", at ({here['x']:.2f}, {here['y']:.2f})"
        if name == "move_to":
            x, y = _finite(arguments.get("x")), _finite(arguments.get("y"))
            target = self._place_target(name, arguments)
            if target is not None:
                x, y = target["x"], target["y"]
            if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                left = math.hypot(float(x) - here["x"], float(y) - here["y"])
                text += f", {left:.2f} m from the target"
        return text

    def _drive_time_trip(self, trips_before: int) -> dict[str, Any] | None:
        """The drive-time zone check's record, if it stopped this motion call."""
        enforcer = self.toolbox.enforcer
        if getattr(enforcer, "drive_time_trips", 0) == trips_before:
            return None
        trip = getattr(enforcer, "last_drive_time_trip", None)
        return dict(trip) if isinstance(trip, dict) else None

    def _drive_time_text(
        self, name: str, trip: dict[str, Any]
    ) -> tuple[str, dict[str, Any]]:
        """Say that the drive-time zone check stopped *name*, in words and as data."""
        record = dict(trip)
        code = str(record.pop("type", "zone_entered_during_move"))
        message = record.pop("message", "")
        text = (
            f"STOPPED: {name} was stopped by the drive-time zone check: {message}. "
            "This checks the position the robot reports, not sensors."
        )
        if self.toolbox.stop_pending():
            text += f" {STOP_NOT_CONFIRMED}"
        try:
            here = self.toolbox._position()
            text += f" Last known position: ({here['x']:.3f}, {here['y']:.3f})."
        except Exception as exc:
            logger.warning("MCP: could not read the position after a stop: %s", exc)
        structured = {
            "status": "stopped",
            "code": code,
            "policy": self.toolbox.enforcer.policy.name,
            "violation": _jsonable(record),
        }
        return text, structured

    def _interrupted_text(self, name: str, interrupted: str, error: str | None) -> str:
        """Say how a motion call ended after a stop or a cancel reached it."""
        if interrupted == "timed_out":
            text = (
                f"STOPPED: {name} was still running after --max-move-seconds "
                f"({self.max_move_seconds:g} s), so the robot was stopped."
            )
        else:
            what = "a stop request" if interrupted == "stopped" else "the client's cancel"
            text = f"STOPPED: {what} arrived during {name}, so it did not finish."
        if self.toolbox.stop_pending():
            text += f" {STOP_NOT_CONFIRMED}"
        try:
            here = self.toolbox._position()
            text += f" Last known position: ({here['x']:.3f}, {here['y']:.3f})."
        except Exception as exc:
            logger.warning("MCP: could not read the position after a stop: %s", exc)
        return f"{text}\n\n{error}" if error else text

    # -- transport -----------------------------------------------------

    def serve(
        self,
        stdin: IO[str] | None = None,
        stdout: IO[str] | None = None,
        *,
        watch_client: bool = False,
    ) -> None:
        """Read messages from *stdin* until EOF, write responses to *stdout*.

        While a request is handled, ``sys.stdout`` points at stderr, so a stray
        ``print`` in an adapter can never corrupt the protocol stream.

        With *watch_client*, stdin is read on a background thread, so the end
        of input is seen during a blocking move: the robot is stopped at once
        and any motion request not yet started is refused. A ``stop`` call or
        a ``notifications/cancelled`` for the running motion call acts the
        same way on that call, and the session goes on. A ``robot_status``
        call read during a move is answered at once, before the move's reply.
        """
        stdin = stdin or sys.stdin
        out = stdout or sys.stdout
        self._lines, self._out = iter(stdin), out
        self._backlog.clear()
        if watch_client:
            self._client_stdin = stdin
            inbox: queue.SimpleQueue[Any] = queue.SimpleQueue()
            self._lines = iter(inbox.get, _EOF)
            self._reader = threading.Thread(
                target=self._read_client, args=(stdin, inbox),
                name="apyrobo-mcp-stdin", daemon=True,
            )
            self._reader.start()
        try:
            self._serve_loop(out)
        except BrokenPipeError:
            self.client_lost("stdout closed")
        finally:
            status = self._status_thread
            if status is not None:
                status.join(STATUS_JOIN_S)
            self._lines = self._out = None

    def _read_client(self, stdin: IO[str], inbox: queue.SimpleQueue[Any]) -> None:
        try:
            for line in stdin:
                # Before the line is queued, so the serving loop cannot reach
                # it first and take a stop nobody has counted.
                if not self._read_ahead(line):
                    inbox.put(line)
        except Exception as exc:
            logger.warning("MCP: reading stdin failed: %s", exc)
        finally:
            self.client_lost("stdin closed")
            inbox.put(_EOF)

    def _read_ahead(self, line: str) -> bool:
        """Act on a stop or cancel as it is read, ahead of the blocked loop.

        Returns True when the line has been dealt with and must not be queued.
        """
        try:
            decoded = json.loads(line)
        except (ValueError, RecursionError):
            return False  # The serving loop answers it with a parse error.
        if self._status_during_motion(decoded):
            return True
        for message in decoded if isinstance(decoded, list) else [decoded]:
            if _is_stop_call(message):
                self._read_stop()
            elif _is_motion_call(message):
                with self._queue_lock:
                    self._unserved_motions.add(message["id"])
            elif isinstance(message, dict) and message.get("method") == "notifications/cancelled":
                params = message.get("params")
                if isinstance(params, dict):
                    self._read_cancel(params.get("requestId"))
        return False

    def _status_during_motion(self, message: Any) -> bool:
        """Start answering a status read now if a move is holding the loop up.

        Not on this thread: it has to go on reading, or a stop sent after a
        status read that blocks in the adapter would never be seen. While one
        read is out, the next waits in the queue like any other request. So
        does a batch, and a read sent before the move started.
        """
        if not self._motion_running or not _is_status_call(message):
            return False
        out = self._out
        if out is None or self._status_running:
            return False
        self._status_running = True
        self._status_thread = threading.Thread(
            target=self._answer_status, args=(message, out),
            name="apyrobo-mcp-status", daemon=True,
        )
        self._status_thread.start()
        return True

    def _answer_status(self, message: dict[str, Any], out: IO[str]) -> None:
        try:
            try:
                response = self.handle(message)
            finally:
                # Before the reply goes out: a client may send the next read
                # the moment it has this one.
                self._status_running = False
            if response is not None:
                self._write(out, response)
        except BrokenPipeError:
            self.client_lost("stdout closed")
        except ValueError as exc:  # The stream closed as the session ended.
            logger.warning("MCP: could not answer a status read: %s", exc)

    def _read_stop(self) -> None:
        received = _utc_now()  # before the robot is told
        with self._queue_lock:
            self._stops_waiting += 1
            self._stop_times.append(received)
        self._interrupt("stopped", received)

    def _read_cancel(self, request_id: Any) -> None:
        """Cancel the running motion call or a queued one; anything else is ignored."""
        if self._motion_running and self._running_id == request_id:
            self._interrupt("cancelled")
        elif isinstance(request_id, (str, int)):
            with self._queue_lock:
                if request_id in self._unserved_motions:
                    self._cancelled_unserved.add(request_id)

    def _cancelled_while_queued(self, message: Any) -> bool:
        """Settle what _read_ahead() counted; True for a call cancelled unserved."""
        with self._queue_lock:
            if _is_stop_call(message):
                self._stops_waiting = max(0, self._stops_waiting - 1)
                # Empty without the stdin thread: the stop is read here.
                self._stop_received = (
                    self._stop_times.popleft() if self._stop_times else _utc_now()
                )
            if not _is_motion_call(message):
                return False
            msg_id = message["id"]
            self._unserved_motions.discard(msg_id)
            cancelled = msg_id in self._cancelled_unserved
            self._cancelled_unserved.discard(msg_id)
        if cancelled:
            params = message["params"]
            arguments = params.get("arguments")
            self._audit_after(
                params["name"], arguments if isinstance(arguments, dict) else {}, "cancelled",
                detail="Cancelled by the client before it started.",
                not_started=True,
            )
        return cancelled

    def _interrupt(self, how: str, received: str | None = None) -> None:
        """Stop the motion call running now, if any. It may start another one later.

        *received*: when the stop call was read; the first one in a move counts.
        """
        seq = self._motion_seq
        if not self._motion_running:
            return
        if self._move_stop_received is None:
            self._move_stop_received = received
        self._interrupted = how
        self.toolbox.stop_reason = {
            "stopped": "A stop request arrived, so the remaining steps did not run.",
            "timed_out": (
                "The call ran longer than --max-move-seconds, so the remaining "
                "steps did not run."
            ),
        }.get(how, "The client cancelled the call, so the remaining steps did not run.")
        logger.warning("MCP: %s during a motion call, stopping the robot", how)
        threading.Thread(
            target=self._stop_motion, args=(seq,), name="apyrobo-mcp-stop", daemon=True
        ).start()

    def _stop_motion(self, seq: int) -> None:
        """Repeat the stop until motion call *seq* returns, as _halt() does.

        A later motion call is not touched: a stop ends the call it reached,
        and the client may move the robot again afterwards.
        """
        while self._motion_running and self._motion_seq == seq:
            try:
                self.toolbox.enforcer.stop()
            except Exception as exc:
                logger.error("MCP: stop during a motion call failed: %s", exc)
            time.sleep(HALT_REPEAT_S)

    def _settle_client(self) -> None:
        """Let the stdin thread catch up before a motion call.

        A stdin that has already closed must refuse every time, but the thread
        may not have reached the end of input yet. While the descriptor is
        readable it has work to do, so wait for it; a client closing after this
        check is the real race, and client_lost() stops that move.
        """
        if self._client_stdin is None:
            return
        deadline = time.monotonic() + STDIN_SETTLE_S
        try:
            fd = self._client_stdin.fileno()
        except (OSError, ValueError):
            return  # No descriptor (StringIO): nothing to wait for.
        try:
            while (
                not self.client_gone
                and select.select([fd], [], [], 0)[0]
                and time.monotonic() < deadline
            ):
                time.sleep(STDIN_SETTLE_POLL_S)
        except (OSError, ValueError):
            self._settle_without_select(deadline)

    def _settle_without_select(self, deadline: float) -> None:
        """Give the stdin thread its time when select cannot watch stdin.

        Windows select takes only sockets, and asking about a pipe directly can
        block while the stdin thread is reading it. So every motion call waits
        out the settle time, a small cost for not moving after the client left.
        """
        while (
            not self.client_gone
            and self.reader_running()
            and time.monotonic() < deadline
        ):
            time.sleep(STDIN_SETTLE_POLL_S)

    def reader_running(self) -> bool:
        """True while the stdin thread is still blocked on a read."""
        return self._reader is not None and self._reader.is_alive()

    def client_lost(self, reason: str) -> None:
        """Nobody is supervising any more: stop the robot from another thread.

        Safe to call from a signal handler, and more than once.
        """
        self.client_gone = True
        self.toolbox.stop_reason = (
            "The MCP client disconnected, so the remaining steps did not run."
        )
        if self._halting:
            return
        self._halting = True
        logger.warning("MCP: client lost (%s), stopping the robot", reason)
        self._halter = threading.Thread(
            target=self._halt, args=(reason,), name="apyrobo-mcp-halt", daemon=True
        )
        self._halter.start()

    def _halt(self, reason: str) -> None:
        logged = False
        while True:
            detail = reason
            try:
                # With no motion call of ours running, cancel(): on ros2://
                # stop() also ends a goal that someone else sent, and closing
                # an idle client must not end an operator's drive.
                if self._motion_running:
                    self.toolbox.enforcer.stop()
                else:
                    self.toolbox.enforcer.cancel()
            except Exception as exc:
                logger.error("MCP: stop after client loss failed: %s", exc)
                detail = f"{reason}; stop failed: {exc}"
            if not logged:
                # Here, not in client_lost(): that also runs in a signal handler.
                self._audit_after("stop", {}, "client_lost", detail=detail)
                logged = True
            if not self._motion_running:
                return
            time.sleep(HALT_REPEAT_S)

    def join_halt(self, timeout: float = HALT_JOIN_S) -> None:
        """Give the stop after a client loss time to finish and be logged."""
        if self._halter is not None:
            self._halter.join(timeout)

    def _serve_loop(self, out: IO[str]) -> None:
        while True:
            message = self._backlog.popleft() if self._backlog else self._next_message()
            if message is _EOF:
                return
            with contextlib.redirect_stdout(sys.stderr):
                if isinstance(message, list) and not message:
                    # JSON-RPC 2.0: an empty batch is a single Invalid Request.
                    response: Any = _error(None, INVALID_REQUEST, "Empty batch")
                elif isinstance(message, list):
                    replies = [r for r in (self.handle(m) for m in message) if r is not None]
                    response = replies or None
                else:
                    response = self.handle(message)
            if response is not None:
                self._write(out, response)

    def _write(self, out: IO[str], response: Any) -> None:
        try:
            with self._write_lock:
                out.write(json.dumps(response, separators=(",", ":")) + "\n")
                out.flush()
        except OSError as exc:
            # Windows reports a closed pipe as EINVAL, not BrokenPipeError.
            raise BrokenPipeError(f"could not write to the client: {exc}") from exc


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _is_tool_call(message: Any) -> bool:
    return (
        isinstance(message, dict)
        and message.get("method") == "tools/call"
        and isinstance(message.get("id"), (str, int))
        and isinstance(message.get("params"), dict)
    )


def _is_stop_call(message: Any) -> bool:
    return _is_tool_call(message) and message["params"].get("name") == "stop"


def _is_status_call(message: Any) -> bool:
    return _is_tool_call(message) and message["params"].get("name") == "robot_status"


def _is_motion_call(message: Any) -> bool:
    if not _is_tool_call(message):
        return False
    name = message["params"].get("name")
    return isinstance(name, str) and name in MOTION_TOOLS


def _declined(msg_id: Any, name: Any, action: Any) -> dict[str, Any]:
    return _tool_result(
        msg_id,
        json.dumps({
            "status": "declined",
            "tool": name,
            "user_action": action or "none",
            "detail": "The user did not confirm this motion command. The robot did not move.",
        }, indent=2),
        is_error=False,
    )


def _server_info() -> dict[str, str]:
    return {"name": "apyrobo", "version": __version__}


def _tool_result(msg_id: Any, text: str, *, is_error: bool) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "result": {"content": [{"type": "text", "text": text}], "isError": is_error},
    }


def _error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def parse_zone(spec: str, what: str = "no-go zone") -> dict[str, float]:
    """Parse ``x_min,y_min,x_max,y_max`` into a rectangle dict."""
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 4:
        raise ValueError(f"{what} must be x_min,y_min,x_max,y_max — got {spec!r}")
    values = []
    for name, part in zip(_ZONE_KEYS, parts, strict=True):
        try:
            values.append(float(part))
        except ValueError:
            raise ValueError(
                f"{what} must be x_min,y_min,x_max,y_max in metres; "
                f"{name} {part!r} is not a number (got {spec!r})"
            ) from None
    x_min, y_min, x_max, y_max = values
    if not all(math.isfinite(v) for v in (x_min, y_min, x_max, y_max)):
        raise ValueError(f"{what} must use finite numbers: {spec!r}")
    if x_min > x_max or y_min > y_max:
        raise ValueError(f"{what} has min > max: {spec!r}")
    return {"x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max}


_POLICY_FILE_KEYS = {
    "name", "base", "max_speed", "max_angular_speed", "no_go_zones", "allowed_areas",
    "check_zones_during_move", "watchdog_interval", "places",
}
_ZONE_KEYS = ("x_min", "y_min", "x_max", "y_max")


def _positive(value: Any, where: str) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        with contextlib.suppress(OverflowError):  # an int too big for a float
            number = float(value)
            # NaN compares false with everything, so it must not get here as
            # a limit: every "speed > limit" check would then pass.
            if math.isfinite(number) and number > 0:
                return number
    raise ValueError(f"{where} must be a positive number, got {value!r}")


def _file_zone(
    raw: Any, index: int, where: str, key: str = "no_go_zones"
) -> dict[str, Any]:
    label = f"{where}: {key}[{index}]"
    if isinstance(raw, str):
        try:
            return parse_zone(raw, "allowed area" if key == "allowed_areas" else "no-go zone")
        except ValueError as exc:
            raise ValueError(f"{label}: {exc}") from None
    if not isinstance(raw, dict):
        raise ValueError(
            f"{label} must be a mapping with x_min, y_min, x_max, y_max "
            f"(and an optional name) or an 'x_min,y_min,x_max,y_max' string"
        )
    if "points" in raw:
        return _file_polygon(raw, label)
    unknown = sorted(set(raw) - set(_ZONE_KEYS) - {"name"})
    if unknown:
        raise ValueError(f"{label} has unknown keys {unknown}")
    missing = [k for k in _ZONE_KEYS if k not in raw]
    if missing:
        raise ValueError(f"{label} is missing {missing}")
    zone: dict[str, Any] = {}
    for field in _ZONE_KEYS:
        value = raw[field]
        number: float | None = None
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            with contextlib.suppress(OverflowError):  # an int too big for a float
                number = float(value)
        if number is None or not math.isfinite(number):
            raise ValueError(f"{label}.{field} must be a finite number, got {value!r}")
        zone[field] = number
    if zone["x_min"] > zone["x_max"] or zone["y_min"] > zone["y_max"]:
        raise ValueError(f"{label} has min > max")
    if "name" in raw:
        if not isinstance(raw["name"], str) or not raw["name"].strip():
            raise ValueError(f"{label}.name must be a non-empty string")
        zone = {"name": raw["name"].strip(), **zone}
    return zone


def _file_polygon(raw: dict[str, Any], label: str) -> dict[str, Any]:
    """A ``{name?, points: [[x, y], ...]}`` no-go zone or allowed area from a policy file."""
    from apyrobo.safety.enforcer import check_area

    unknown = sorted(set(raw) - {"name", "points"})
    if unknown:
        raise ValueError(f"{label} has unknown keys {unknown}; a polygon takes name and points")
    zone: dict[str, Any] = {"points": raw["points"]}
    try:
        check_area(zone, "polygon")
    except ValueError as exc:
        raise ValueError(f"{label}: {exc}") from None
    zone["points"] = [[float(x), float(y)] for x, y in raw["points"]]
    if "name" in raw:
        if not isinstance(raw["name"], str) or not raw["name"].strip():
            raise ValueError(f"{label}.name must be a non-empty string")
        zone = {"name": raw["name"].strip(), **zone}
    return zone


class _JsonObject(dict[str, Any]):
    """A JSON object that remembers which keys were written more than once."""

    repeated: list[str]


def _json_object(pairs: list[tuple[str, Any]]) -> _JsonObject:
    obj = _JsonObject(pairs)
    keys = [key for key, _ in pairs]
    obj.repeated = sorted({key for key in keys if keys.count(key) > 1})
    return obj


def _repeated_keys(text: str, data: Any) -> list[tuple[str, str]]:
    """Keys written twice in one mapping of a policy file, as ``(where, key)``.

    Both parsers keep the last of two equal keys without a word: a second
    ``no_go_zones`` block would drop every zone of the first. ``where`` is
    empty at the top level, else a path such as ``no_go_zones[0]``.
    """
    import yaml

    found: list[tuple[str, str]] = []
    seen: set[int] = set()  # a YAML alias can point at a mapping that holds it

    def walk(value: Any, at: str) -> None:
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, _JsonObject):
            found.extend((at, key) for key in value.repeated)
            pairs = list(value.items())
        elif isinstance(value, yaml.MappingNode):
            pairs = [(str(key.value), item) for key, item in value.value]
            # "<<" merges another mapping in and may be written more than once.
            keys = [key for key, _ in pairs if key != "<<"]
            found.extend((at, key) for key in sorted({k for k in keys if keys.count(k) > 1}))
        elif isinstance(value, (list, yaml.SequenceNode)):
            items = value if isinstance(value, list) else value.value
            for i, item in enumerate(items):
                walk(item, f"{at}[{i}]")
            return
        else:
            return
        for key, item in pairs:
            walk(item, f"{at}.{key}" if at else key)

    walk(data if isinstance(data, _JsonObject) else yaml.compose(text, Loader=yaml.SafeLoader), "")
    return found


def _file_places(raw: Any, where: str) -> dict[str, tuple[float, float]]:
    """The ``places`` of a policy file, ``{name: [x, y]}`` in metres."""
    if raw is None:  # the key with every place commented out
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: places must map names to [x, y], like kitchen: [4.0, 1.5]")
    places: dict[str, tuple[float, float]] = {}
    seen: dict[str, str] = {}
    for name, spot in raw.items():
        if not isinstance(name, str):
            raise ValueError(f"{where}: place name {name!r} must be text; put it in quotes")
        clean = " ".join(name.split())
        if not clean:
            raise ValueError(f"{where}: a place name must not be empty")
        key = place_key(name)
        if key in seen:
            raise ValueError(
                f"{where}: places {seen[key]!r} and {name!r} are the same name; "
                "upper or lower case, extra spaces and a leading 'the' do not count"
            )
        seen[key] = name
        numbers: list[float] = []
        if isinstance(spot, list) and len(spot) == 2:
            for value in spot:
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    with contextlib.suppress(OverflowError):  # an int too big for a float
                        numbers.append(float(value))
        if len(numbers) != 2 or not all(math.isfinite(n) for n in numbers):
            raise ValueError(
                f"{where}: place {clean!r} must be [x, y], two finite numbers in metres, "
                f"got {spot!r}"
            )
        places[clean] = (numbers[0], numbers[1])
    return places


def load_policy_file(path: str | Path) -> dict[str, Any]:
    """Read a JSON or YAML safety policy file for ``apyrobo mcp --policy-file``.

    Accepted keys (all optional): ``name``, ``base`` (``default`` or
    ``strict``), ``max_speed`` (m/s), ``max_angular_speed`` (rad/s) and
    ``no_go_zones`` and ``allowed_areas`` — lists of
    ``{name?, x_min, y_min, x_max, y_max}`` mappings or
    ``"x_min,y_min,x_max,y_max"`` strings, in metres; a no-go zone or an
    allowed area may also be a polygon, ``{name?, points: [[x, y], ...]}``.
    ``check_zones_during_move`` (``true`` or ``false``) turns on the
    drive-time zone check, like ``--check-zones-during-move``.
    ``watchdog_interval`` (seconds, 0.2 to 10) sets how often that check and
    the watchdog run during a move, like ``--watchdog-interval``.
    ``places`` names spots, ``{name: [x, y]}`` in metres, for ``robot_status``
    to list; it is not a limit, and a move to one is checked like any other.
    ``allowed_areas``, when
    present, must list at least one area: an empty list would quietly mean
    "anywhere".

    Any problem (missing file, bad syntax, unknown key, a key written twice,
    wrong type) raises
    ``ValueError`` with a readable message; nothing falls back silently.
    """
    import yaml

    p = Path(path)
    where = str(p)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read policy file {where}: {exc.strerror or exc}") from None
    try:
        # YAML is a superset of JSON, so .yaml/.yml and any other suffix use it.
        data = (
            json.loads(text, object_pairs_hook=_json_object)
            if p.suffix.lower() == ".json"
            else yaml.safe_load(text)
        )
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        fmt = "JSON" if p.suffix.lower() == ".json" else "YAML"
        raise ValueError(f"policy file {where} is not valid {fmt}: {exc}") from None
    if not isinstance(data, dict):
        raise ValueError(f"policy file {where} must contain a mapping of settings at the top level")
    repeated = _repeated_keys(text, data)
    if repeated:
        at, key = repeated[0]
        raise ValueError(
            f"{where}: {at or 'the file'} lists {key!r} twice, and only the last one "
            "would count; write it once"
        )
    unknown = sorted(set(data) - _POLICY_FILE_KEYS)
    if unknown:
        raise ValueError(
            f"policy file {where} has unknown keys {unknown}; "
            f"allowed: {sorted(_POLICY_FILE_KEYS)}"
        )
    out: dict[str, Any] = {}
    if "name" in data:
        if not isinstance(data["name"], str) or not data["name"].strip():
            raise ValueError(f"{where}: name must be a non-empty string")
        out["name"] = data["name"].strip()
    if "base" in data:
        from apyrobo.safety.enforcer import POLICY_REGISTRY

        if not isinstance(data["base"], str):
            raise ValueError(f"{where}: base must be a policy name such as 'default' or 'strict'")
        if data["base"] not in POLICY_REGISTRY:
            # Checked here, not only at server start, so apyrobo mcp config and
            # keepout refuse the file too instead of printing a config the
            # server will not start with (and an empty base no longer means
            # 'default' without a word).
            raise ValueError(
                f"{where}: unknown policy {data['base']!r} in base; "
                f"choose from {sorted(POLICY_REGISTRY)}"
            )
        out["base"] = data["base"]
    for key in ("max_speed", "max_angular_speed"):
        if key in data:
            out[key] = _positive(data[key], f"{where}: {key}")
    zones = data.get("no_go_zones", [])
    if zones is None:
        zones = []
    if not isinstance(zones, list):
        raise ValueError(f"{where}: no_go_zones must be a list")
    out["no_go_zones"] = [_file_zone(z, i, where) for i, z in enumerate(zones)]
    if "allowed_areas" in data:
        areas = data["allowed_areas"]
        if not isinstance(areas, list) or not areas:
            raise ValueError(
                f"{where}: allowed_areas must list at least one area; "
                "remove the key to allow anywhere outside the no-go zones"
            )
        out["allowed_areas"] = [
            _file_zone(a, i, where, "allowed_areas") for i, a in enumerate(areas)
        ]
    if "check_zones_during_move" in data:
        flag = data["check_zones_during_move"]
        if not isinstance(flag, bool):
            raise ValueError(f"{where}: check_zones_during_move must be true or false")
        out["check_zones_during_move"] = flag
    if "watchdog_interval" in data:
        out["watchdog_interval"] = watchdog_interval_seconds(
            data["watchdog_interval"], f"{where}: watchdog_interval"
        )
    if "places" in data:
        out["places"] = _file_places(data["places"], where)
    return out


WATCHDOG_INTERVAL_MIN = 0.2
WATCHDOG_INTERVAL_MAX = 10.0


def watchdog_interval_seconds(value: Any, where: str = "--watchdog-interval") -> float:
    """Check a watchdog interval: a number of seconds from 0.2 to 10.

    Below 0.2 s the watchdog would poll the robot's position faster than
    most adapters update it; above 10 s the drive-time check would let a
    robot cross most rooms between two looks.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        with contextlib.suppress(OverflowError):
            number = float(value)
            if math.isfinite(number) and WATCHDOG_INTERVAL_MIN <= number <= WATCHDOG_INTERVAL_MAX:
                return number
    raise ValueError(
        f"{where} must be a number of seconds from {WATCHDOG_INTERVAL_MIN:g} "
        f"to {WATCHDOG_INTERVAL_MAX:g}, got {value!r}"
    )


# Providers that plan through litellm. Without it they would fall back to
# the rule planner on every call, and only a stderr line would say so.
_LITELLM_PROVIDERS = ("llm", "tool_calling")
# Providers that plan without a model: --model means nothing to them.
_MODELLESS_PROVIDERS = ("rule", "multi_turn")


def resolve_planner(provider: str, model: str | None = None) -> tuple[str, str | None]:
    """``(planner, model)`` the server plans with, for ``--provider`` and ``--model``.

    ``claude`` or ``anthropic`` plans with the Anthropic default model, as in
    ``apyrobo plan``; ``--model`` overrides it. ``--model`` with a planner
    that takes no model is refused rather than ignored, so nobody believes a
    model planned when the rule planner did.
    """
    from apyrobo.llm_models import resolve_provider

    planner, model = resolve_provider(provider, model)
    if model and planner in _MODELLESS_PROVIDERS:
        raise ValueError(
            f"--model needs an LLM provider; --provider {provider} plans without a "
            f"model. Use --provider llm --model {model}"
        )
    return planner, model


def _check_provider_installed(provider: str) -> None:
    """Refuse to start with a planner that is unknown or cannot be imported.

    ``apyrobo mcp selftest`` calls this too: it plans with the rule planner,
    so without the check it would pass a config whose server never starts.
    """
    from apyrobo.llm_models import PROVIDER_ALIASES, resolve_provider
    from apyrobo.skills.agent import _PROVIDERS

    known = ["rule", "auto", *(name for name in _PROVIDERS if name != "rule")]
    planner = resolve_provider(provider)[0]
    if planner not in known:
        raise ValueError(
            f"unknown --provider {provider!r}; choose one of "
            f"{', '.join([*known, *PROVIDER_ALIASES])}"
        )
    if planner in _LITELLM_PROVIDERS and importlib.util.find_spec("litellm") is None:
        raise ImportError(
            f"--provider {provider} needs litellm, which is not installed. "
            "Install it with: pip install 'apyrobo[llm]', "
            "or use --provider rule (the default)"
        )


def _connect_robot(robot: Any, robot_uri: str) -> None:
    """Connect an adapter that is not connected once created, such as vda5050://.

    ros2:// joins the ROS graph when it is created. Its connect() only adds a
    monitor that reconnects when odometry stops, so it is not called here.
    """
    if robot.is_connected or robot_uri.split("://", 1)[0] == "ros2":
        return
    try:
        robot.connect()
    except Exception as exc:
        where = ""
        with contextlib.suppress(Exception):
            where = f" (broker {robot.get_health()['broker']})"
        raise ConnectionError(f"could not connect to {robot_uri}{where}: {exc}") from exc


def build_server(
    robot_uri: str = "mock://turtlebot4",
    policy: str | None = None,
    max_speed: float | None = None,
    no_go_zones: list[dict[str, float]] | None = None,
    provider: str = "rule",
    agent: Any = None,
    policy_file: str | Path | None = None,
    confirm_moves: bool = False,
    allowed_areas: list[dict[str, float]] | None = None,
    audit_log: str | Path | None = None,
    max_move_seconds: float | None = None,
    check_zones_during_move: bool = False,
    watchdog_interval: float | None = None,
    model: str | None = None,
) -> MCPServer:
    """Discover the robot, wrap it in a safety enforcer and return the server.

    Precedence: ``max_speed`` and ``policy`` given here override the policy
    file; ``no_go_zones`` and ``allowed_areas`` given here are added to the
    file's; the
    file overrides the base policy (``policy`` or the file's ``base``,
    else ``default``). ``audit_log`` is the path of the ``--audit-log`` file,
    opened here so that a path that cannot be written stops the start.
    ``check_zones_during_move`` (``--check-zones-during-move``) turns the
    drive-time zone check on; the file's key can turn it on too, and
    neither can turn the other off. ``watchdog_interval``
    (``--watchdog-interval``) overrides the file's ``watchdog_interval``;
    with neither, the policy's default (2 s) stays. ``provider`` takes the
    aliases ``apyrobo plan`` takes (``claude``, ``openai``, …) and ``model``
    (``--model``) names the LLM; see :func:`resolve_planner`.
    """
    from apyrobo.core.robot import Robot
    from apyrobo.safety.enforcer import POLICY_REGISTRY, SafetyEnforcer, SafetyPolicy

    if max_speed is not None:
        max_speed = _positive(max_speed, "--max-speed")
    if max_move_seconds is not None:
        max_move_seconds = _positive(max_move_seconds, "--max-move-seconds")
    if watchdog_interval is not None:
        watchdog_interval = watchdog_interval_seconds(watchdog_interval)
    if agent is None:
        _check_provider_installed(provider)
        provider, model = resolve_planner(provider, model)
    log = AuditLog(audit_log) if audit_log is not None else None
    file_cfg = load_policy_file(policy_file) if policy_file is not None else {}
    base_name = policy or file_cfg.get("base") or "default"
    base = POLICY_REGISTRY.get(base_name)
    if base is None:
        raise ValueError(f"unknown policy {base_name!r}; choose from {sorted(POLICY_REGISTRY)}")
    name = file_cfg.get("name", base.name)
    if max_speed is not None or no_go_zones or allowed_areas:
        name = f"{name}+cli"
    speed = max_speed if max_speed is not None else file_cfg.get("max_speed", base.max_speed)
    safety = SafetyPolicy(
        name=name,
        max_speed=speed,
        max_angular_speed=file_cfg.get("max_angular_speed", base.max_angular_speed),
        collision_zones=(
            list(base.collision_zones)
            + list(file_cfg.get("no_go_zones", []))
            + list(no_go_zones or [])
        ),
        allowed_areas=(
            list(base.allowed_areas)
            + list(file_cfg.get("allowed_areas", []))
            + list(allowed_areas or [])
        ),
        human_proximity_limit=base.human_proximity_limit,
        move_timeout=base.move_timeout,
        speed_profile=base.speed_profile,
        check_zones_during_move=(
            bool(check_zones_during_move) or file_cfg.get("check_zones_during_move", False)
        ),
    )
    interval = (
        watchdog_interval if watchdog_interval is not None
        else file_cfg.get("watchdog_interval")
    )
    if interval is not None:
        safety.watchdog_interval = interval
    with contextlib.redirect_stdout(sys.stderr):
        robot = Robot.discover(robot_uri)
        if agent is None:
            from apyrobo.skills.agent import Agent

            agent = Agent(provider=provider, **({"model": model} if model else {}))
        _connect_robot(robot, robot_uri)
    enforcer = SafetyEnforcer(robot, policy=safety)
    toolbox = RobotToolbox(robot, enforcer, agent, robot_uri)
    toolbox.places = file_cfg.get("places", {})
    return MCPServer(
        toolbox,
        confirm_moves=confirm_moves,
        audit_log=log,
        max_move_seconds=max_move_seconds,
    )
