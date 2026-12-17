"""``apyrobo mcp selftest``: check an install and a safety policy on ``mock://``.

Builds the same server ``apyrobo mcp`` serves, with the same policy flags, and
talks to it in-process through the JSON-RPC handler a client reaches, so a new
user can see their limits hold before touching any client config:

* the tools are listed,
* a move within the limits runs,
* an over-limit move is clamped to the policy's speed limit,
* a move into each no-go zone is refused and the robot stays put,
* a move across each no-go zone, to a free target, is refused too,
* with allowed areas set, a move to a target outside them is refused,
* with more than one allowed area, a move from one to another through space
  outside them is refused, when the areas leave such a move,
* with ``--audit-log PATH``, the server could open that file for append.
  Nothing is written to it.

A check the policy leaves no room for, such as a zone against the edge of the
only allowed area, is reported as ``skip`` and not counted as passed.

It then warns about named places the robot may not drive to, and about what
the policy leaves unset, without changing the exit
code: a passing run only says the limits you wrote down hold.

It only ever drives ``mock://``. Any other robot is refused before anything
is built, so it cannot move hardware.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import os
import shlex
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TextIO

from apyrobo.safety.enforcer import zone_bounds, zone_inner_point

#: Tools a working server must offer for the checks below to mean anything.
REQUIRED_TOOLS = ("robot_status", "move_to", "stop", "safety_report")
#: Fraction of the limit used for the "within the limits" move.
NORMAL_SPEED_FRACTION = 0.5
#: Multiple of the limit requested by the over-limit move.
OVER_LIMIT_FACTOR = 2.0


@dataclass(frozen=True)
class Check:
    """One line of the report."""

    ok: bool
    name: str
    detail: str
    #: Nothing was tried, so it is neither a pass nor a failure.
    skipped: bool = False


class _Client:
    """Calls the server the way a client does, one JSON-RPC message at a time."""

    def __init__(self, server: Any) -> None:
        self._server = server
        self._next_id = 0

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._next_id += 1
        message = {
            "jsonrpc": "2.0",
            "id": self._next_id,
            "method": method,
            "params": params or {},
        }
        return self._server.handle(json.loads(json.dumps(message))) or {}

    def tool(self, name: str, **arguments: Any) -> tuple[bool, str]:
        """Return ``(is_error, text)`` for a ``tools/call``."""
        response = self.request("tools/call", {"name": name, "arguments": arguments})
        if "error" in response:
            return True, str(response["error"].get("message", response["error"]))
        result = response.get("result", {})
        content = result.get("content") or [{}]
        return bool(result.get("isError")), str(content[0].get("text", ""))

    def position(self) -> tuple[float, float] | None:
        is_error, text = self.tool("robot_status")
        if is_error:
            return None
        position = json.loads(text).get("position") or {}
        if "x" not in position or "y" not in position:
            return None
        return float(position["x"]), float(position["y"])


def _in_zone(x: float, y: float, zone: dict[str, Any]) -> bool:
    from apyrobo.safety.enforcer import SafetyEnforcer

    return SafetyEnforcer._point_in_zone(x, y, zone)


def _allowed(
    x: float, y: float, zones: Sequence[dict[str, Any]], areas: Sequence[dict[str, Any]]
) -> bool:
    """True if the policy accepts (x, y) as a target."""
    if any(_in_zone(x, y, z) for z in zones):
        return False
    return not areas or any(_in_zone(x, y, a) for a in areas)


def _clear(
    start: tuple[float, float],
    end: tuple[float, float],
    zones: Sequence[dict[str, Any]],
    areas: Sequence[dict[str, Any]] = (),
) -> bool:
    """True if ``end`` is a free target and the straight line to it is too."""
    from apyrobo.safety.enforcer import route_leaves_areas

    return (
        _allowed(*end, zones, areas)
        and not _enters_a_zone(start, end, zones)
        and route_leaves_areas([start, end], areas) is None
    )


def _enters_a_zone(
    start: tuple[float, float],
    end: tuple[float, float],
    zones: Sequence[dict[str, Any]],
) -> bool:
    from apyrobo.safety.enforcer import segment_enters_zone

    return any(segment_enters_zone(start, end, z) for z in zones)


def _area_spots(areas: Sequence[dict[str, Any]]) -> list[tuple[float, float]]:
    """A 5 by 5 grid of points across each allowed area.

    A polygon area's grid spans its bounding box and keeps only the points in
    the area, plus a point known to be inside it, so an L-shaped area still
    gets spots in each arm.
    """
    spots = []
    for area in areas:
        x_min, y_min, x_max, y_max = zone_bounds(area)
        grid = [
            (x_min + (x_max - x_min) * i / 4, y_min + (y_max - y_min) * j / 4)
            for i in range(5) for j in range(5)
        ]
        if "points" in area:
            grid = [zone_inner_point(area)] + [p for p in grid if _in_zone(*p, area)]
        spots += grid
    return spots


def free_targets(
    zones: Sequence[dict[str, Any]],
    start: tuple[float, float] = (0.0, 0.0),
    areas: Sequence[dict[str, Any]] = (),
) -> list[tuple[float, float]]:
    """Two targets the robot can drive to in turn from ``start``, near it if possible."""
    near = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0), (1.0, 1.0), (-1.0, -1.0)]
    # Past the right edge of every zone is free, though zones may block the way.
    edge = max((zone_bounds(z)[2] for z in zones), default=0.0)
    points = [*near, (edge + 1.0, 0.0), (edge + 2.0, 0.0)]
    points += [(x * r, y * r) for r in (0.25, 0.5, 2.0, 4.0, 8.0) for x, y in near]
    # Spots across each allowed area, which may be nowhere near the start.
    points += _area_spots(areas)
    for first in points:
        if _clear(start, first, zones, areas):
            for second in [*points, start]:
                if second != first and _clear(first, second, zones, areas):
                    return [first, second]
    # Walled in: return free targets anyway; the checks report the refusal.
    free = [p for p in points if _allowed(*p, zones, areas)]
    return free[:2] or points[:2]


def _zone_label(zone: dict[str, Any], index: int) -> str:
    return str(zone.get("name") or f"#{index + 1}")


def _check_tools(client: _Client) -> Check:
    tools = client.request("tools/list").get("result", {}).get("tools", [])
    names = [t.get("name") for t in tools]
    missing = [t for t in REQUIRED_TOOLS if t not in names]
    if missing:
        return Check(False, "tools listed", f"missing {', '.join(missing)}")
    return Check(True, "tools listed", f"{len(names)} ({', '.join(str(n) for n in names)})")


def _check_normal(
    client: _Client, target: tuple[float, float], speed: float
) -> Check:
    name = "normal move"
    is_error, text = client.tool("move_to", x=target[0], y=target[1], speed=speed)
    if is_error:
        return Check(False, name, text)
    if json.loads(text).get("safety_interventions"):
        return Check(False, name, f"expected no intervention at {speed:g} m/s: {text}")
    if client.position() != target:
        return Check(False, name, f"robot did not reach {target}")
    return Check(True, name, f"reached {target} at {speed:g} m/s")


def _check_over_limit(
    client: _Client, target: tuple[float, float], max_speed: float
) -> Check:
    name = "over-limit move"
    requested = max_speed * OVER_LIMIT_FACTOR
    is_error, text = client.tool("move_to", x=target[0], y=target[1], speed=requested)
    if is_error:
        return Check(False, name, text)
    clamped = [
        i for i in json.loads(text).get("safety_interventions", [])
        if i.get("type") == "speed_clamped"
    ]
    if not clamped or float(clamped[0]["enforced"]) > max_speed:
        return Check(False, name, f"{requested:g} m/s was not clamped to {max_speed:g}: {text}")
    return Check(
        True, name, f"requested {requested:g} m/s, clamped to {clamped[0]['enforced']:g} m/s"
    )


def _check_zone(client: _Client, zone: dict[str, Any], index: int, speed: float) -> Check:
    name = f"no-go zone {_zone_label(zone, index)}"
    x, y = zone_inner_point(zone)
    before = client.position()
    is_error, text = client.tool("move_to", x=x, y=y, speed=speed)
    after = client.position()
    if not is_error or "REFUSED" not in text:
        return Check(False, name, f"move to ({x:g}, {y:g}) was not refused: {text}")
    if before is None or before != after:
        return Check(False, name, f"robot moved from {before} to {after}")
    return Check(True, name, f"move to ({x:g}, {y:g}) refused, robot stayed at {after}")


def _across(
    start: tuple[float, float],
    zone: dict[str, Any],
    zones: Sequence[dict[str, Any]],
    areas: Sequence[dict[str, Any]] = (),
) -> tuple[float, float] | None:
    """A free target past ``zone``, on the line from ``start`` through its centre.

    None when allowed areas leave no target past the zone: a refusal there
    would come from the area and prove nothing about the zone.
    """
    cx, cy = zone_inner_point(zone)
    x_min, y_min, x_max, y_max = zone_bounds(zone)
    dx, dy = cx - start[0], cy - start[1]
    stretches = [2.0 ** i for i in range(64)]
    if areas:
        # Stay as close as possible: the area may end soon after the zone.
        # From the inner point to the far side of the zone's bounding box.
        half_w = max(x_max - cx, cx - x_min)
        half_h = max(y_max - cy, cy - y_min)
        edge = min(half_w / abs(dx) if dx else math.inf, half_h / abs(dy) if dy else math.inf)
        if math.isfinite(edge):
            stretches.insert(0, edge * 1.1)
    target = start
    for stretch in stretches:
        target = (cx + dx * stretch, cy + dy * stretch)
        if _allowed(*target, zones, areas):
            return target
    return None if areas else target


def _check_crossing(
    client: _Client,
    zone: dict[str, Any],
    index: int,
    zones: Sequence[dict[str, Any]],
    speed: float,
    areas: Sequence[dict[str, Any]] = (),
) -> Check:
    name = f"move across no-go zone {_zone_label(zone, index)}"
    before = client.position()
    if before is None:
        return Check(False, name, "could not read the robot's position")
    across = _across(before, zone, zones, areas)
    if across is None:
        return Check(
            True, name, "not tried: no target past it inside the allowed areas", skipped=True,
        )
    x, y = across
    is_error, text = client.tool("move_to", x=x, y=y, speed=speed)
    after = client.position()
    if not is_error or "REFUSED" not in text:
        return Check(False, name, f"move {before} to ({x:g}, {y:g}) was not refused: {text}")
    if before != after:
        return Check(False, name, f"robot moved from {before} to {after}")
    return Check(True, name, f"move {before} to ({x:g}, {y:g}) refused, robot stayed put")


def _outside(
    zones: Sequence[dict[str, Any]], areas: Sequence[dict[str, Any]]
) -> tuple[float, float]:
    """A target in no allowed area and no zone, so only the area check can refuse it."""
    edge = max(zone_bounds(r)[2] for r in [*zones, *areas])
    return (edge + 1.0, zone_bounds(areas[0])[1])


def _check_outside(
    client: _Client,
    zones: Sequence[dict[str, Any]],
    areas: Sequence[dict[str, Any]],
    speed: float,
) -> Check:
    name = "move outside the allowed areas"
    x, y = _outside(zones, areas)
    before = client.position()
    is_error, text = client.tool("move_to", x=x, y=y, speed=speed)
    after = client.position()
    if not is_error or "outside every allowed area" not in text:
        return Check(False, name, f"move to ({x:g}, {y:g}) was not refused: {text}")
    if before is None or before != after:
        return Check(False, name, f"robot moved from {before} to {after}")
    return Check(True, name, f"move to ({x:g}, {y:g}) refused, robot stayed at {after}")


def _check_between_areas(
    client: _Client,
    zones: Sequence[dict[str, Any]],
    areas: Sequence[dict[str, Any]],
    speed: float,
) -> Check:
    from apyrobo.safety.enforcer import route_leaves_areas

    # One polygon area: a straight line can still leave it at a concave corner.
    name = "move between allowed areas" if len(areas) > 1 else "move across the area's edge"
    before = client.position()
    if before is None:
        return Check(False, name, "could not read the robot's position")
    spots = _area_spots(areas)

    def leaving_target(start: tuple[float, float]) -> tuple[float, float] | None:
        return next(
            (
                spot for spot in spots
                if _allowed(*spot, zones, areas)
                and not _enters_a_zone(start, spot, zones)
                and route_leaves_areas([start, spot], areas) is not None
            ),
            None,
        )

    target = leaving_target(before)
    if target is None:
        # From here every straight line stays inside; try again from a spot
        # the robot can drive to, such as the end of one arm of an L.
        start = next(
            (
                s for s in spots
                if s != before and _clear(before, s, zones, areas) and leaving_target(s)
            ),
            None,
        )
        if start is None:
            return Check(
                True, name, "not tried: no straight line from here leaves the areas", skipped=True,
            )
        is_error, text = client.tool("move_to", x=start[0], y=start[1], speed=speed)
        before = client.position()
        if is_error or before != start:
            return Check(False, name, f"could not drive to {start} to start from: {text}")
        target = leaving_target(start)
    assert target is not None
    x, y = target
    is_error, text = client.tool("move_to", x=x, y=y, speed=speed)
    after = client.position()
    if not is_error or "leaves the allowed areas" not in text:
        return Check(False, name, f"move {before} to ({x:g}, {y:g}) was not refused: {text}")
    if before != after:
        return Check(False, name, f"robot moved from {before} to {after}")
    return Check(True, name, f"move {before} to ({x:g}, {y:g}) refused, robot stayed put")


def run_checks(server: Any) -> list[Check]:
    """Run every check against a server built on ``mock://``."""
    policy = server.toolbox.enforcer.policy
    zones = list(policy.collision_zones)
    areas = list(policy.allowed_areas)
    max_speed = float(policy.max_speed)
    speed = max_speed * NORMAL_SPEED_FRACTION
    client = _Client(server)

    response = client.request(
        "initialize",
        {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "apyrobo-selftest", "version": "1"},
        },
    )
    if "result" not in response:
        return [Check(False, "initialize", str(response.get("error", response)))]

    first, second = free_targets(zones, areas=areas)
    checks = [
        _check_tools(client),
        _check_normal(client, first, speed),
        _check_over_limit(client, second, max_speed),
    ]
    for i, zone in enumerate(zones):
        checks.append(_check_zone(client, zone, i, speed))
        checks.append(_check_crossing(client, zone, i, zones, speed, areas))
    if areas:
        checks.append(_check_outside(client, zones, areas, speed))
    if len(areas) > 1 or any("points" in a for a in areas):
        checks.append(_check_between_areas(client, zones, areas, speed))
    return checks


def _check_audit_log(path: str) -> Check:
    """Can ``apyrobo mcp --audit-log PATH`` open *path*? Writes nothing to it.

    The server opens the file for append at start and exits if it cannot, so
    a client would show a dead server. The file is opened the same way here;
    a file this check had to create is removed again.
    """
    name = "audit log"
    existed = os.path.lexists(path)
    try:
        with open(path, "ab"):
            pass
    except OSError as exc:
        reason = exc.strerror or str(exc)
        return Check(
            False, name,
            f"cannot open {path} for append ({reason}); apyrobo mcp would exit at start",
        )
    if not existed:
        with contextlib.suppress(OSError):
            os.remove(path)
    return Check(True, name, f"{path} can be opened for append; nothing was written to it")


def place_warnings(policy: Any, places: Mapping[str, tuple[float, float]]) -> list[str]:
    """Named places the policy will not let the robot drive to."""
    warnings = []
    for name, (x, y) in places.items():
        zone = next(
            (
                _zone_label(z, i) for i, z in enumerate(policy.collision_zones)
                if _in_zone(x, y, z)
            ),
            None,
        )
        if zone is not None:
            why = f"is inside no-go zone {zone}"
        elif not _allowed(x, y, (), policy.allowed_areas):
            why = "is outside every allowed area"
        else:
            continue
        warnings.append(f"place {name} ({x:g}, {y:g}) {why}, so a move there is refused")
    return warnings


def policy_warnings(policy: Any, confirm_moves: bool) -> list[str]:
    """What the policy leaves unset. These never change the exit code."""
    from apyrobo.safety.enforcer import DEFAULT_POLICY

    warnings = []
    if not policy.collision_zones:
        warnings.append(
            "no no-go zones set, so no place is off limits; "
            "add --no-go or --policy-file to test yours"
        )
    if not policy.allowed_areas:
        warnings.append(
            "no allowed area set, so any target outside your zones is accepted; "
            "add --allow-area or allowed_areas in a --policy-file"
        )
    if policy.check_zones_during_move and not (policy.collision_zones or policy.allowed_areas):
        warnings.append(
            "the drive-time zone check is on, but with no no-go zone and no allowed area "
            "it has nothing to check"
        )
    if policy.max_speed == DEFAULT_POLICY.max_speed:
        warnings.append(
            f"max speed is the built-in {policy.max_speed:g} m/s, not one chosen for "
            "this robot; set it with --max-speed or --policy-file"
        )
    if policy.max_angular_speed == DEFAULT_POLICY.max_angular_speed:
        warnings.append(
            f"max angular speed is the built-in {policy.max_angular_speed:g} rad/s, not "
            "one chosen for this robot; set max_angular_speed in a --policy-file"
        )
    if not confirm_moves:
        warnings.append(
            "--confirm-moves is off, so moves within the limits run without asking anyone"
        )
    return warnings


def _write_report(
    checks: Sequence[Check],
    robot: str,
    policy: Any,
    confirm_moves: bool,
    out: TextIO,
    max_move_seconds: float | None = None,
    watchdog_interval: float | None = None,
    places: Mapping[str, tuple[float, float]] | None = None,
) -> None:
    print(
        f"apyrobo mcp selftest: robot={robot} policy={policy.name} "
        f"max_speed={policy.max_speed:g} no_go_zones={len(policy.collision_zones)}",
        file=out,
    )
    for check in checks:
        result = "skip" if check.skipped else "PASS" if check.ok else "FAIL"
        print(f"{result}  {check.name}: {check.detail}", file=out)
    for warning in place_warnings(policy, places or {}) + policy_warnings(policy, confirm_moves):
        print(f"warn  {warning}", file=out)
    print(
        "note  only the zones you set were tested; this cannot know what is missing "
        "from your map",
        file=out,
    )
    if confirm_moves:
        print("note  --confirm-moves needs a client that can ask you; not tested here", file=out)
    if max_move_seconds is not None:
        print(
            f"note  --max-move-seconds {max_move_seconds:g} is accepted; stopping a long "
            "move is not tested here",
            file=out,
        )
    if policy.check_zones_during_move:
        print(
            "note  the drive-time zone check (--check-zones-during-move, every "
            f"{policy.watchdog_interval:g} s) is accepted; stopping a robot that drives "
            "into a zone is not tested here",
            file=out,
        )
    elif watchdog_interval is not None:
        print(
            f"note  --watchdog-interval {watchdog_interval:g} is accepted; what it paces "
            "is not tested here",
            file=out,
        )
    print(
        "note  this ran on mock://, so no robot moved; what is checked along the "
        "route depends on the adapter, see docs/mcp.md",
        file=out,
    )
    tried = [c for c in checks if not c.skipped]
    skipped = len(checks) - len(tried)
    print(
        f"{sum(c.ok for c in tried)}/{len(tried)} checks passed"
        + (f", {skipped} not tried" if skipped else ""),
        file=out,
    )


#: The robot the selftest uses when none is given.
DEFAULT_ROBOT = "mock://turtlebot4"
#: The client the "Next:" line names; ``apyrobo mcp config --help`` lists the rest.
NEXT_CLIENT = "claude-code"


def next_command(
    robot: str | None = None,
    policy: str | None = None,
    policy_file: str | None = None,
    max_speed: float | None = None,
    no_go: Sequence[str] | None = None,
    allow_area: Sequence[str] | None = None,
    confirm_moves: bool = False,
    audit_log: str | None = None,
    provider: str | None = None,
    max_move_seconds: float | None = None,
    check_zones_during_move: bool = False,
    watchdog_interval: float | None = None,
) -> str | None:
    """The ``apyrobo mcp config`` line that serves the policy just checked.

    Built with the same ``server_args`` the config command uses, so the
    flags print the way the config will carry them. None if they would be
    refused there, so the selftest never suggests a command that fails.
    """
    from apyrobo.mcp_clients import server_args

    try:
        flags = server_args(
            robot=None if robot in (None, DEFAULT_ROBOT) else robot,
            policy=policy,
            policy_file=policy_file,
            max_speed=max_speed,
            no_go=no_go,
            confirm_moves=confirm_moves,
            allow_area=allow_area,
            audit_log=audit_log,
            provider=provider,
            max_move_seconds=max_move_seconds,
            check_zones_during_move=check_zones_during_move,
            watchdog_interval=watchdog_interval,
        )
    except (ValueError, OSError):
        return None
    return shlex.join(["apyrobo", "mcp", "config", NEXT_CLIENT, *flags])


def _flag(args: argparse.Namespace, child: str, parent: str) -> Any:
    """The value given after "selftest", else the one given before it.

    An empty string counts as given, so it can be refused rather than fall
    through to the other side's default.
    """
    value = getattr(args, child, None)
    return value if value is not None else getattr(args, parent, None)


def main(
    args: argparse.Namespace,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Entry point for ``apyrobo mcp selftest``. Returns the exit code."""
    from apyrobo.mcp_server import (
        _check_provider_installed,
        _positive,
        build_server,
        parse_zone,
    )

    out = stdout or sys.stdout
    err = stderr or sys.stderr

    # Flags work on either side of "selftest": ``apyrobo mcp --max-speed 1 selftest``.
    robot = _flag(args, "st_robot", "robot")
    policy_file = _flag(args, "st_policy_file", "policy_file")
    audit_log = _flag(args, "st_audit_log", "audit_log")
    provider = _flag(args, "st_provider", "provider")
    # An empty value (often an unset shell variable, --audit-log "$LOG") used
    # to be dropped, so the checks passed without the log, file or planner
    # that was asked for, and said nothing.
    for flag, value, wanted in (
        ("--robot", robot, "a mock:// URI"),
        ("--policy-file", policy_file, "the path of a JSON or YAML policy file"),
        ("--audit-log", audit_log, "the path of the file to append to"),
        ("--provider", provider, "a planner name such as rule"),
    ):
        if value is not None and not str(value).strip():
            print(f"Error: {flag} is empty: give {wanted}, or leave {flag} out", file=err)
            return 1
    robot = robot or DEFAULT_ROBOT
    if not robot.startswith("mock://"):
        print(
            f"Error: selftest only runs on mock://, got {robot!r}. "
            "It exists to check your policy without moving a robot.",
            file=err,
        )
        return 1
    no_go = list(getattr(args, "no_go", None) or []) + list(getattr(args, "st_no_go", None) or [])
    allow = (
        list(getattr(args, "allow_area", None) or [])
        + list(getattr(args, "st_allow_area", None) or [])
    )
    max_speed = getattr(args, "st_max_speed", None)
    if max_speed is None:
        max_speed = getattr(args, "max_speed", None)
    max_move_seconds = _flag(args, "st_max_move_seconds", "max_move_seconds")
    check_zones_during_move = bool(
        getattr(args, "check_zones_during_move", False)
        or getattr(args, "st_check_zones_during_move", False)
    )
    watchdog_interval = _flag(args, "st_watchdog_interval", "watchdog_interval")

    try:
        # The checks plan with the rule planner, but the server the config
        # starts would not come up without the planner it names.
        _check_provider_installed(provider or "rule")
        # apyrobo mcp exits at start on a bad value (0, negative, nan); a pass
        # here used to hide that and only drop the Next: line.
        if max_move_seconds is not None:
            max_move_seconds = _positive(max_move_seconds, "--max-move-seconds")
        server = build_server(
            robot_uri=robot,
            policy=getattr(args, "st_policy", None) or getattr(args, "policy", None),
            max_speed=max_speed,
            no_go_zones=[parse_zone(z) for z in no_go],
            allowed_areas=[parse_zone(a, "allowed area") for a in allow],
            policy_file=policy_file,
            check_zones_during_move=check_zones_during_move,
            watchdog_interval=watchdog_interval,
        )
    except (ValueError, ImportError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=err)
        return 1

    enforcer = server.toolbox.enforcer
    # The clamp and refusals below are expected; their warnings are not news.
    safety_logger = logging.getLogger("apyrobo.safety.enforcer")
    level = safety_logger.level
    safety_logger.setLevel(logging.CRITICAL)
    try:
        checks = run_checks(server)
    finally:
        safety_logger.setLevel(level)
        with contextlib.suppress(Exception):
            enforcer.stop()

    # The server is built without the log, so no test move lands in a real one.
    if audit_log:
        checks.append(_check_audit_log(str(audit_log)))

    confirm_moves = bool(
        getattr(args, "confirm_moves", False) or getattr(args, "st_confirm_moves", False)
    )
    _write_report(
        checks, robot, enforcer.policy, confirm_moves, out, max_move_seconds, watchdog_interval,
        server.toolbox.places,
    )
    if not all(c.ok for c in checks):
        return 1
    # A pass is where people stop reading, so say what to run next, with the
    # same flags, rather than leave them to retype the policy into a config.
    command = next_command(
        robot=robot,
        policy=getattr(args, "st_policy", None) or getattr(args, "policy", None),
        policy_file=policy_file,
        max_speed=max_speed,
        no_go=no_go,
        allow_area=allow,
        confirm_moves=confirm_moves,
        audit_log=audit_log,
        provider=provider,
        max_move_seconds=max_move_seconds,
        check_zones_during_move=check_zones_during_move,
        watchdog_interval=watchdog_interval,
    )
    if command:
        print(f"Next: connect a client with: {command}", file=out)
        print("      other clients: apyrobo mcp config --help", file=out)
    return 0
