"""
Safety Enforcer — hard constraints on every command sent through it.

The SafetyEnforcer wraps a Robot instance and intercepts every command,
rejecting or clamping anything that violates the active safety policy.
It sits between the executor and the robot — invisible to agents.

Features (SF-01 through SF-12):
    SF-01: Move timeout via threading.Timer — auto stop() on expiry
    SF-02: Human proximity enforcement via WorldState detections
    SF-03: ESCALATE recovery — webhook + pause + wait for human ACK
    SF-04: Audit log — persist every violation/intervention to StateStore
    SF-05: Runtime watchdog — compare odometry vs commanded; e-stop on divergence
    SF-06: Speed profiles — ramp-up/ramp-down instead of instant max
    SF-07: Dynamic collision zones — load/update from WorldState at runtime
    SF-10: Battery-aware safety — refuse task if battery < return cost
    SF-11: Policy hot-swap — change policy without restarting executor
"""

from __future__ import annotations

import copy
import logging
import math
import numbers
import threading
import time
import weakref
from collections.abc import Sequence
from typing import Any, Callable, NoReturn

from apyrobo.core.robot import Robot
from apyrobo.core.schemas import SafetyPolicyRef, RobotCapability

logger = logging.getLogger(__name__)

# The drive-time zone check never calls a position stale before this many
# seconds, however short the watchdog interval is.
POSITION_STALE_MIN_S = 1.0

# A robot this close to its target, in metres, counts as arrived.
ARRIVED_M = 0.5


class SafetyViolation(Exception):
    """Raised when a command violates a safety constraint."""
    pass


class EscalationTimeout(Exception):
    """Raised when human ACK is not received within the escalation timeout."""
    pass


# ---------------------------------------------------------------------------
# SF-06: Speed Profile
# ---------------------------------------------------------------------------

class SpeedProfile:
    """
    Ramp-up and ramp-down speed envelope.

    Instead of instantly applying max speed, the robot accelerates
    from zero to target speed over ramp_up_seconds, and decelerates
    over ramp_down_seconds before stopping.

    Usage:
        profile = SpeedProfile(ramp_up_s=1.0, ramp_down_s=0.5)
        effective = profile.compute(requested=1.5, elapsed=0.3, remaining_dist=0.2)
    """

    def __init__(
        self,
        ramp_up_s: float = 1.0,
        ramp_down_s: float = 0.5,
        min_speed: float = 0.05,
    ) -> None:
        self.ramp_up_s = max(0.01, ramp_up_s)
        self.ramp_down_s = max(0.01, ramp_down_s)
        self.min_speed = min_speed

    def compute(
        self,
        requested: float,
        elapsed: float = 0.0,
        remaining_dist: float | None = None,
    ) -> float:
        """
        Compute effective speed given current phase of motion.

        Args:
            requested: The target speed (already clamped by policy).
            elapsed: Seconds since the move command started.
            remaining_dist: If known, distance to goal (triggers ramp-down).

        Returns the effective speed to apply.
        """
        # Ramp-up phase
        ramp_up_factor = min(1.0, elapsed / self.ramp_up_s)
        speed = requested * ramp_up_factor

        # Ramp-down phase (if we know remaining distance)
        if remaining_dist is not None and remaining_dist > 0:
            # Decel distance = speed * ramp_down_s / 2 (constant decel)
            decel_dist = requested * self.ramp_down_s / 2.0
            if remaining_dist < decel_dist:
                ramp_down_factor = remaining_dist / decel_dist
                speed = min(speed, requested * ramp_down_factor)

        return max(self.min_speed, speed)

    def __repr__(self) -> str:
        return f"<SpeedProfile up={self.ramp_up_s}s down={self.ramp_down_s}s>"


# ---------------------------------------------------------------------------
# SF-04: Audit Entry
# ---------------------------------------------------------------------------

class SafetyAuditEntry:
    """A single safety audit record."""

    def __init__(
        self,
        event_type: str,
        robot_id: str,
        details: dict[str, Any],
        policy_name: str = "",
        timestamp: float | None = None,
    ) -> None:
        self.event_type = event_type  # violation, intervention, escalation, watchdog, etc.
        self.robot_id = robot_id
        self.details = details
        self.policy_name = policy_name
        self.timestamp = timestamp or time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type,
            "robot_id": self.robot_id,
            "details": self.details,
            "policy_name": self.policy_name,
            "timestamp": self.timestamp,
        }


# ---------------------------------------------------------------------------
# Safety Policy
# ---------------------------------------------------------------------------

def check_speed_cap(value: Any, what: str) -> float:
    """Return *value* unchanged if it is a finite number above 0.

    A cap of NaN or inf caps nothing, and 0 or a negative cap would be
    sent to the robot as the speed, so both raise ``ValueError``. Booleans
    and strings are refused too, at policy creation rather than at the
    first move.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Real)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{what} must be a positive number, got {value!r}")
    return value


def _is_real(value: Any) -> bool:
    """True for a number other than NaN; booleans and strings are not numbers."""
    return (
        not isinstance(value, bool)
        and isinstance(value, numbers.Real)
        and not math.isnan(value)
    )


def _check_distance(value: Any, what: str) -> float:
    """Return *value* if it is a distance of 0 or more; infinity is allowed.

    Nothing is ever less or more than NaN, so a NaN limit never trips.
    """
    if not _is_real(value) or value < 0:
        raise ValueError(f"{what} must be a number of 0 or more, got {value!r}")
    return value


def _is_finite(value: Any) -> bool:
    """True for a real number that is neither NaN nor infinite."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


def _check_percent(value: Any, what: str) -> float:
    """Return *value* if it is a number from 0 to 100."""
    if not _is_real(value) or not 0 <= value <= 100:
        raise ValueError(f"{what} must be a number from 0 to 100, got {value!r}")
    return value


def _check_seconds(value: Any, what: str) -> float:
    """Return *value* if a timer can wait that many seconds.

    The timers behind these limits run in their own thread. One that is
    given infinity, NaN or a string dies there, and the limit never acts.
    """
    if not _is_real(value) or not 0 < value <= threading.TIMEOUT_MAX:
        raise ValueError(
            f"{what} must be a number of seconds above 0 and at most "
            f"{threading.TIMEOUT_MAX:.0f}, got {value!r}"
        )
    return value


class SafetyPolicy:
    """
    A concrete safety policy with enforceable constraints.

    Constraints:
        - max_speed: Hard cap on movement speed (m/s)
        - max_angular_speed: Hard cap on rotation speed (rad/s); either
          cap that is not a finite number above 0 raises ``ValueError``
        - collision_zones: List of zones the robot cannot enter: rectangles
          (x_min/x_max/y_min/y_max) or simple polygons ({"points": [[x, y], ...]});
          a zone with min > max, a bound that is not a number, or a polygon
          that is not simple raises ``ValueError``
        - allowed_areas: Areas a move target must fall in, rectangles or simple
          polygons in the same two forms as collision_zones; empty means
          anywhere outside the collision zones
        - human_proximity_limit: Minimum distance to maintain from humans (m),
          0 or more
        - move_timeout: Max seconds a move command can run before auto-stop;
          None means no timeout
        - watchdog_tolerance: Max divergence (m) between odometry and command,
          0 or more; infinity means never stop for it
        - min_battery_pct: Minimum battery percentage to accept new tasks,
          0 to 100; 0 means no floor
        - watchdog_interval: Seconds between two watchdog checks during a move
        - escalation_timeout: Seconds escalate() waits for a human; None
          means it waits until one answers
        - speed_profile: Ramp-up/ramp-down speed envelope, not applied to moves
        - check_zones_during_move: Off by default. When on, every watchdog
          tick (each watchdog_interval during a move) also checks the
          robot's reported position: entering a collision zone, or leaving
          every allowed area, stops the robot. This checks the odometry the
          adapter reports, not sensors; a zone or area the robot was
          already in when the move started does not count until it leaves
          it once. If the adapter says how old that position is
          (get_position_age(); ros2:// does) and it is older than 1 s or two
          watchdog intervals, whichever is longer, the robot is stopped too

    A limit that could never act, such as a floor of NaN or a timeout of
    infinity, raises ``ValueError`` when the policy is made.
    """

    def __init__(
        self,
        name: str = "default",
        max_speed: float = 1.5,
        max_angular_speed: float = 2.0,
        collision_zones: list[dict[str, float]] | None = None,
        human_proximity_limit: float = 0.5,
        move_timeout: float | None = 120.0,
        watchdog_tolerance: float = 2.0,
        min_battery_pct: float = 15.0,
        speed_profile: SpeedProfile | None = None,
        escalation_timeout: float | None = 300.0,
        watchdog_interval: float = 2.0,
        allowed_areas: list[dict[str, float]] | None = None,
        check_zones_during_move: bool = False,
    ) -> None:
        self.name = name
        self.max_speed = check_speed_cap(max_speed, "max_speed")
        self.max_angular_speed = check_speed_cap(
            max_angular_speed, "max_angular_speed"
        )
        self.collision_zones = list(collision_zones or [])
        self.allowed_areas = list(allowed_areas or [])
        for zone in self.collision_zones:
            check_area(zone, "collision zone")
        for area in self.allowed_areas:
            check_area(area, "allowed area")
        self.human_proximity_limit = _check_distance(
            human_proximity_limit, "human_proximity_limit"
        )
        self.move_timeout = (
            None if move_timeout is None
            else _check_seconds(move_timeout, "move_timeout")
        )
        self.watchdog_tolerance = _check_distance(
            watchdog_tolerance, "watchdog_tolerance"
        )
        self.min_battery_pct = _check_percent(min_battery_pct, "min_battery_pct")
        self.speed_profile = speed_profile
        self.escalation_timeout = (
            None if escalation_timeout is None
            else _check_seconds(escalation_timeout, "escalation_timeout")
        )
        self.watchdog_interval = _check_seconds(watchdog_interval, "watchdog_interval")
        self.check_zones_during_move = bool(check_zones_during_move)

    @classmethod
    def from_ref(cls, ref: SafetyPolicyRef) -> SafetyPolicy:
        """Create a policy from a SafetyPolicyRef schema."""
        return cls(
            name=ref.policy_name,
            max_speed=1.5 if ref.max_speed is None else ref.max_speed,
            collision_zones=ref.collision_zones,
            human_proximity_limit=ref.human_proximity_limit or 0.5,
        )

    def __repr__(self) -> str:
        return (
            f"SafetyPolicy(name={self.name!r}, max_speed={self.max_speed}, "
            f"max_angular_speed={self.max_angular_speed}, "
            f"zones={len(self.collision_zones)}, proximity={self.human_proximity_limit}, "
            f"move_timeout={self.move_timeout}s)"
        )


# Default policies
DEFAULT_POLICY = SafetyPolicy(
    name="default", max_speed=1.5, max_angular_speed=2.0,
    human_proximity_limit=0.5, move_timeout=120.0,
)
STRICT_POLICY = SafetyPolicy(
    name="strict", max_speed=0.5, max_angular_speed=1.0,
    human_proximity_limit=1.0, move_timeout=60.0,
    speed_profile=SpeedProfile(ramp_up_s=2.0, ramp_down_s=1.0),
)

POLICY_REGISTRY: dict[str, SafetyPolicy] = {
    "default": DEFAULT_POLICY,
    "strict": STRICT_POLICY,
}


def _registered_policy(name: str) -> SafetyPolicy:
    """Return the registered policy called *name*, or raise ValueError.

    A misspelt name ("Strict", "stirct") must not quietly run the default
    policy, whose limits are looser than the one the caller asked for.
    """
    policy = POLICY_REGISTRY.get(name)
    if policy is None:
        raise ValueError(
            f"unknown safety policy {name!r}; choose from {sorted(POLICY_REGISTRY)} "
            "or pass a SafetyPolicy"
        )
    return policy


# ---------------------------------------------------------------------------
# Safety Enforcer
# ---------------------------------------------------------------------------

#: A gap between two areas narrower than this share of a segment is rounding.
_SPAN_TOLERANCE = 1e-9


def describe_area(area: dict[str, Any]) -> str:
    """A zone or allowed area in words: ``'dock' (x 2 to 4, y 2 to 4)``."""
    if "points" in area:
        corners = ", ".join(f"({x:g}, {y:g})" for x, y in polygon_points(area))
        name = area.get("name")
        return f"'{name}' (polygon {corners})" if name else f"(polygon {corners})"
    bounds = (
        f"(x {area.get('x_min', float('-inf')):g} to "
        f"{area.get('x_max', float('inf')):g}, "
        f"y {area.get('y_min', float('-inf')):g} to "
        f"{area.get('y_max', float('inf')):g})"
    )
    name = area.get("name")
    return f"'{name}' {bounds}" if name else bounds


_BOUND_DEFAULTS = (
    ("x_min", float("-inf")), ("x_max", float("inf")),
    ("y_min", float("-inf")), ("y_max", float("inf")),
)


def check_area(area: Any, what: str = "collision zone") -> None:
    """
    Raise ``ValueError`` for a zone or allowed area the checks cannot use.

    A bound may be left out (it is then open on that side), but a bound
    that is given must be a number other than NaN, and each min must not
    exceed its max. An inverted zone would otherwise block nothing.
    """
    if not isinstance(area, dict):
        raise ValueError(
            f"{what} must be a dict of x_min/x_max/y_min/y_max or points, got {area!r}"
        )
    if "points" in area:
        _check_polygon(area, what)
        return
    for key, _ in _BOUND_DEFAULTS:
        if key not in area:
            continue
        value = area[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or math.isnan(value):
            raise ValueError(f"{what} {key} must be a number, got {value!r}")
    bounds = {key: area.get(key, default) for key, default in _BOUND_DEFAULTS}
    if bounds["x_min"] > bounds["x_max"] or bounds["y_min"] > bounds["y_max"]:
        raise ValueError(f"{what} has min > max: {area!r}")


def segment_enters_zone(
    start: tuple[float, float],
    end: tuple[float, float],
    zone: dict[str, Any],
) -> bool:
    """
    True if the straight line from ``start`` to ``end`` enters ``zone``.

    Liang-Barsky clipping against the rectangle, edges included as in
    ``SafetyEnforcer._point_in_zone``. A start strictly inside the zone is
    never "entering": a robot that is already in a zone may drive out of it.
    A start on the edge may leave, but not drive in across the zone.
    A polygon zone (``points``) follows the same rules.
    """
    if "points" in zone:
        return _segment_enters_polygon(start, end, polygon_points(zone))
    x0, y0 = start
    if (
        zone.get("x_min", float("-inf")) < x0 < zone.get("x_max", float("inf"))
        and zone.get("y_min", float("-inf")) < y0 < zone.get("y_max", float("inf"))
    ):
        return False
    span = _clip_segment(start, end, zone)
    return span is not None and span[1] > 0.0


# -- Polygon zones ----------------------------------------------------------
# A collision zone may be {"name"?, "points": [[x, y], ...]}: a simple polygon
# in the map frame, in metres. Edges count as inside, as for rectangles.

#: A point this close (m) to a polygon edge is on it, so inside the zone.
_EDGE_TOLERANCE = 1e-9


def polygon_points(zone: dict[str, Any]) -> list[tuple[float, float]]:
    """A polygon zone's corners as floats, without a repeated closing point."""
    points = [(float(x), float(y)) for x, y in zone["points"]]
    if len(points) > 1 and points[0] == points[-1]:
        points.pop()
    return points


def zone_bounds(zone: dict[str, Any]) -> tuple[float, float, float, float]:
    """``x_min, y_min, x_max, y_max`` of a rectangle, or of a polygon's corners."""
    if "points" in zone:
        xs, ys = zip(*polygon_points(zone), strict=True)
        return min(xs), min(ys), max(xs), max(ys)
    return (
        float(zone["x_min"]), float(zone["y_min"]),
        float(zone["x_max"]), float(zone["y_max"]),
    )


def zone_inner_point(zone: dict[str, Any]) -> tuple[float, float]:
    """A point strictly inside the zone: a rectangle's centre, or for a polygon
    (which may be concave, so its centre may lie outside) the middle of the first
    stretch inside it along a line between its two lowest corner heights."""
    if "points" not in zone:
        x_min, y_min, x_max, y_max = zone_bounds(zone)
        return (x_min + x_max) / 2, (y_min + y_max) / 2
    points = polygon_points(zone)
    low, next_low = sorted({y for _, y in points})[:2]
    y = (low + next_low) / 2  # no corner lies at this height
    xs = sorted(
        a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
        for a, b in _edges(points)
        if (a[1] > y) != (b[1] > y)
    )
    return (xs[0] + xs[1]) / 2, y


def _cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _edges(
    points: list[tuple[float, float]],
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    return list(zip(points, points[1:] + points[:1], strict=True))


def _on_edge(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> bool:
    length = math.hypot(b[0] - a[0], b[1] - a[1])
    if abs(_cross(a, b, p)) > _EDGE_TOLERANCE * length:
        return False
    tol = _EDGE_TOLERANCE
    return (
        min(a[0], b[0]) - tol <= p[0] <= max(a[0], b[0]) + tol
        and min(a[1], b[1]) - tol <= p[1] <= max(a[1], b[1]) + tol
    )


def _strictly_inside_polygon(p: tuple[float, float], points: list[tuple[float, float]]) -> bool:
    """Even-odd ray cast; a point on an edge is not strictly inside."""
    inside = False
    for a, b in _edges(points):
        if _on_edge(p, a, b):
            return False
        if (a[1] > p[1]) != (b[1] > p[1]):
            x_cross = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if p[0] < x_cross:
                inside = not inside
    return inside


def point_in_polygon(p: tuple[float, float], points: list[tuple[float, float]]) -> bool:
    """True if ``p`` is inside the polygon or on its edge."""
    return any(_on_edge(p, a, b) for a, b in _edges(points)) or _strictly_inside_polygon(
        p, points
    )


def _segment_enters_polygon(
    start: tuple[float, float],
    end: tuple[float, float],
    points: list[tuple[float, float]],
) -> bool:
    """``segment_enters_zone`` for a polygon: touches it anywhere after the start."""
    if _strictly_inside_polygon(start, points):
        return False
    if point_in_polygon(end, points):
        return True
    r = (end[0] - start[0], end[1] - start[1])
    rr = r[0] * r[0] + r[1] * r[1]
    if rr == 0:
        return False
    for a, b in _edges(points):
        s = (b[0] - a[0], b[1] - a[1])
        qp = (a[0] - start[0], a[1] - start[1])
        denom = r[0] * s[1] - r[1] * s[0]
        if denom != 0:
            t = (qp[0] * s[1] - qp[1] * s[0]) / denom
            u = (qp[0] * r[1] - qp[1] * r[0]) / denom
            if _SPAN_TOLERANCE < t <= 1.0 and -_SPAN_TOLERANCE <= u <= 1.0 + _SPAN_TOLERANCE:
                return True
        elif abs(qp[0] * r[1] - qp[1] * r[0]) <= _EDGE_TOLERANCE * math.sqrt(rr):
            # Collinear: the edge lies on the line; any overlap after the start counts.
            t0 = (qp[0] * r[0] + qp[1] * r[1]) / rr
            t1 = ((b[0] - start[0]) * r[0] + (b[1] - start[1]) * r[1]) / rr
            if max(t0, t1) > _SPAN_TOLERANCE and min(t0, t1) <= 1.0:
                return True
    return False


def _segments_touch(
    a: tuple[float, float], b: tuple[float, float],
    c: tuple[float, float], d: tuple[float, float],
) -> bool:
    """True if closed segments a-b and c-d share any point."""
    d1, d2 = _cross(c, d, a), _cross(c, d, b)
    d3, d4 = _cross(a, b, c), _cross(a, b, d)
    if ((d1 > 0) != (d2 > 0)) and d1 != 0 and d2 != 0 and (
        (d3 > 0) != (d4 > 0)) and d3 != 0 and d4 != 0:
        return True
    return (
        (d1 == 0 and _on_edge(a, c, d)) or (d2 == 0 and _on_edge(b, c, d))
        or (d3 == 0 and _on_edge(c, a, b)) or (d4 == 0 and _on_edge(d, a, b))
    )


def _check_polygon(area: dict[str, Any], what: str) -> None:
    """Raise ``ValueError`` unless ``area["points"]`` is a usable simple polygon."""
    if any(key in area for key, _ in _BOUND_DEFAULTS):
        raise ValueError(f"{what} gives both points and x_min/x_max/y_min/y_max; use one form")
    raw = area["points"]
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{what} points must be a list of [x, y] pairs, got {raw!r}")
    for point in raw:
        if not isinstance(point, (list, tuple)) or len(point) != 2 or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            for v in point
        ):
            raise ValueError(f"{what} point must be [x, y] with finite numbers, got {point!r}")
    points = polygon_points(area)
    if len(set(points)) != len(points):
        raise ValueError(f"{what} repeats a point: {raw!r}")
    if len(points) < 3:
        raise ValueError(f"{what} needs at least 3 distinct points, got {raw!r}")
    if all(_cross(points[0], points[1], p) == 0 for p in points[2:]):
        raise ValueError(f"{what} has no area (all points on one line): {raw!r}")
    edges = _edges(points)
    n = len(edges)
    for i in range(n):
        a, b = edges[i]
        c = edges[(i + 1) % n][1]
        if _cross(a, b, c) == 0 and (b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (
            c[1] - b[1]
        ) < 0:
            raise ValueError(f"{what} folds back on itself at {b}: {raw!r}")
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue  # adjacent through the closing edge
            if _segments_touch(a, b, *edges[j]):
                raise ValueError(f"{what} edges cross (not a simple polygon): {raw!r}")
    if sum(a[0] * b[1] - b[0] * a[1] for a, b in edges) == 0:
        raise ValueError(f"{what} has no area: {raw!r}")


def _clip_segment(
    start: tuple[float, float],
    end: tuple[float, float],
    rect: dict[str, Any],
) -> tuple[float, float] | None:
    """The stretch of ``start``->``end`` inside ``rect``, as fractions, or None."""
    x0, y0 = start
    dx, dy = end[0] - x0, end[1] - y0
    x_min = rect.get("x_min", float("-inf"))
    x_max = rect.get("x_max", float("inf"))
    y_min = rect.get("y_min", float("-inf"))
    y_max = rect.get("y_max", float("inf"))

    t_in, t_out = 0.0, 1.0
    for p, q in (
        (-dx, x0 - x_min), (dx, x_max - x0),
        (-dy, y0 - y_min), (dy, y_max - y0),
    ):
        if p == 0:
            if q < 0:
                return None
        elif p < 0:
            t_in = max(t_in, q / p)
        else:
            t_out = min(t_out, q / p)
        if t_in > t_out:
            return None
    return t_in, t_out


def _area_spans(
    start: tuple[float, float],
    end: tuple[float, float],
    area: dict[str, Any],
) -> list[tuple[float, float]]:
    """The stretches of ``start``->``end`` inside ``area``, as fractions, edges included."""
    if "points" not in area:
        span = _clip_segment(start, end, area)
        return [] if span is None else [span]
    points = polygon_points(area)

    def at(t: float) -> tuple[float, float]:
        return start[0] + (end[0] - start[0]) * t, start[1] + (end[1] - start[1]) * t

    r = (end[0] - start[0], end[1] - start[1])
    rr = r[0] * r[0] + r[1] * r[1]
    if rr == 0:
        return [(0.0, 1.0)] if point_in_polygon(start, points) else []
    # Cut the segment where it meets an edge or passes a corner; between two
    # cuts it is wholly inside or wholly outside, so its middle decides.
    cuts = {0.0, 1.0}
    for a, b in _edges(points):
        s = (b[0] - a[0], b[1] - a[1])
        qp = (a[0] - start[0], a[1] - start[1])
        denom = r[0] * s[1] - r[1] * s[0]
        if denom != 0:
            t = (qp[0] * s[1] - qp[1] * s[0]) / denom
            u = (qp[0] * r[1] - qp[1] * r[0]) / denom
            if -_SPAN_TOLERANCE <= u <= 1.0 + _SPAN_TOLERANCE:
                cuts.add(t)
        for corner in (a, b):
            cuts.add(((corner[0] - start[0]) * r[0] + (corner[1] - start[1]) * r[1]) / rr)
    ts = sorted(t for t in cuts if 0.0 <= t <= 1.0)
    spans: list[tuple[float, float]] = []
    for t0, t1 in zip(ts, ts[1:], strict=False):
        if point_in_polygon(at((t0 + t1) / 2), points):
            if spans and spans[-1][1] >= t0 - _SPAN_TOLERANCE:
                spans[-1] = (spans[-1][0], t1)
            else:
                spans.append((t0, t1))
    for t in ts:  # a corner or edge only touched, like a rectangle's corner
        if not any(a <= t <= b for a, b in spans) and point_in_polygon(at(t), points):
            spans.append((t, t))
    return sorted(spans)


def route_leaves_areas(
    route: Sequence[tuple[float, float]],
    areas: Sequence[dict[str, Any]],
) -> tuple[float, float] | None:
    """
    Return the first point where ``route`` leaves the union of ``areas``, or None.

    Areas that touch or overlap count as one space, edges included. A route
    that starts outside every area may drive in: only the stretch after it
    first enters one is checked.
    """
    entered = False
    for start, end in zip(route, route[1:], strict=False):
        spans = sorted(span for area in areas for span in _area_spans(start, end, area))
        if not spans:
            if entered:
                return start
            continue
        reached = 0.0 if entered else spans[0][0]
        entered = True
        for t_in, t_out in spans:
            if t_in > reached + _SPAN_TOLERANCE:
                break
            reached = max(reached, t_out)
        if reached < 1.0 - _SPAN_TOLERANCE:
            return (
                start[0] + (end[0] - start[0]) * reached,
                start[1] + (end[1] - start[1]) * reached,
            )
    return None


def _watchdog_tick(ref: weakref.ref[SafetyEnforcer]) -> None:
    """Run one watchdog check, unless the enforcer has been freed."""
    enforcer = ref()
    if enforcer is None:
        return
    try:
        enforcer._watchdog_check()
    except SafetyViolation:
        pass  # logged where the robot was stopped, and nobody catches it here
    except Exception as exc:
        logger.error(
            "SAFETY WATCHDOG: the check failed, so this move is no longer watched: %s: %s",
            type(exc).__name__, exc,
        )


class SafetyEnforcer:
    """
    Wraps a Robot and enforces safety constraints on every command.

    Usage:
        enforcer = SafetyEnforcer(robot, policy="default")
        enforcer.move(x=2.0, y=3.0, speed=5.0)  # speed clamped to max
        enforcer.move(x=10.0, y=10.0)  # rejected if in collision zone

    The enforcer is transparent — it has the same API as Robot.
    """

    def __init__(
        self,
        robot: Robot,
        policy: str | SafetyPolicy = "default",
        world_state: Any = None,
        state_store: Any = None,
        webhook_emitter: Any = None,
        battery_monitor: Any = None,
    ) -> None:
        self._robot = robot
        if isinstance(policy, str):
            self._policy = _registered_policy(policy)
        else:
            self._policy = policy
        self._violations: list[dict[str, Any]] = []
        self._interventions: list[dict[str, Any]] = []
        self._audit_log: list[SafetyAuditEntry] = []
        # The speed of the last command handed to the robot, after all limits.
        self.last_speed: float | None = None
        # How many moves were handed to the robot (rotations not counted).
        self.moves_sent = 0

        # SF-02/SF-07: WorldState integration
        self._world_state = world_state

        # SF-04: StateStore for persistent audit
        self._state_store = state_store

        # SF-03: Webhook for escalation
        self._webhook_emitter = webhook_emitter

        # SF-10: Battery monitor
        self._battery_monitor = battery_monitor

        # SF-01: Move timeout tracking
        self._move_timer: threading.Timer | None = None
        self._move_start_time: float | None = None
        # The latest move sent, and whether the robot's move() has returned
        # for it without an error. Some adapters return at once, so a return
        # alone does not mean that the robot has arrived.
        self._current_move = object()
        self._move_returned = False
        self._lock = threading.Lock()
        # Replaced by every stop() and cancel(), and when the enforcer stops
        # the robot by itself, see _refuse_if_stopped(). Not
        # a counter behind a lock: a signal handler may call stop() on a
        # thread that holds that lock, and a stop must never wait.
        self._last_stop = object()

        # SF-05: Watchdog state
        self._last_commanded_position: tuple[float, float] | None = None
        # Closest the robot has been to the commanded position since the
        # move was sent. Divergence is measured from here, so a robot that
        # is still on its way is not taken for one that went astray.
        self._closest_to_target: float | None = None
        self._watchdog_active = False
        self._watchdog_timer: threading.Timer | None = None
        self._watchdog_triggered_count = 0
        self._watchdog_read_failing = False  # warn once per run of failed reads
        # Drive-time zone check (check_zones_during_move): the collision
        # zones the robot is in, and whether it is outside every allowed
        # area, as first seen during the current move. Those do not trip
        # until the robot has left them once. None: not seen yet.
        self._zones_at_start: set[int] | None = None
        self._outside_areas_at_start: bool | None = None
        # How many moves the drive-time zone check has stopped, and the last
        # one's record. Counted before the robot is stopped, so a caller
        # whose move returns because of that stop always sees it.
        self.drive_time_trips = 0
        self.last_drive_time_trip: dict[str, Any] | None = None

        # SF-03: Escalation state
        self._escalation_event = threading.Event()
        self._escalation_pending = False

        logger.info("SafetyEnforcer active: %s", self._policy)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def robot(self) -> Robot:
        return self._robot

    @property
    def policy(self) -> SafetyPolicy:
        return self._policy

    @property
    def audit_log(self) -> list[SafetyAuditEntry]:
        return list(self._audit_log)

    # ------------------------------------------------------------------
    # SF-11: Policy hot-swap
    # ------------------------------------------------------------------

    def swap_policy(self, new_policy: str | SafetyPolicy) -> SafetyPolicy:
        """
        Hot-swap the active safety policy without restarting.

        Returns the previous policy. An unknown policy name raises ValueError
        and leaves the active policy in place.
        """
        old = self._policy
        if isinstance(new_policy, str):
            self._policy = _registered_policy(new_policy)
        else:
            self._policy = new_policy
        self._record_audit("policy_swap", {
            "old_policy": old.name,
            "new_policy": self._policy.name,
        })
        logger.info(
            "SAFETY: Policy swapped from %s → %s", old.name, self._policy.name,
        )
        return old

    # ------------------------------------------------------------------
    # Pass-throughs
    # ------------------------------------------------------------------

    def capabilities(self, **kwargs: Any) -> RobotCapability:
        """Pass-through to robot capabilities."""
        return self._robot.capabilities(**kwargs)

    # ------------------------------------------------------------------
    # SF-01 + SF-02 + SF-06 + SF-07 + SF-10: Move with full enforcement
    # ------------------------------------------------------------------

    def move(self, x: float, y: float, speed: float | None = None) -> None:
        """Run a move through the safety stack; a refusal keeps its reason.

        The reason is stored on the violation because a caller going through
        SkillExecutor gets no exception text back.
        """
        try:
            self._enforced_move(x, y, speed)
        except SafetyViolation as exc:
            if self._violations:
                self._violations[-1].setdefault("message", str(exc))
            raise

    def _enforced_move(self, x: float, y: float, speed: float | None = None) -> None:
        """
        Move command with full safety enforcement stack.

        Enforcements (in order):
            1. Battery check (SF-10)
            2. Speed clamping + speed profile (SF-06)
            3. Static collision zone check (target)
            4. Allowed area check (target), when any are set
            5. Dynamic collision zone check (SF-07, target)
            6. Path check: the route must not enter a zone or leave the
               allowed areas. That is the planner's route on adapters that
               plan their own, refused if none comes back, and the straight
               line on the others
            7. Human proximity check (SF-02)
            8. Move timeout (SF-01)
            9. No stop() or cancel() came in during the checks above
        """
        last_stop = self._last_stop
        self._reject_bad_numbers("move", x=x, y=y, speed=speed)
        if speed is not None and speed < 0:
            self._reject_bad_value("move", f"speed must be 0 or more, got {speed!r}")

        # --- SF-10: Battery check ---
        if self._battery_monitor is not None:
            pos = self._robot.get_position()
            dx = x - pos[0]
            dy = y - pos[1]
            distance = math.sqrt(dx * dx + dy * dy)
            if not self._battery_monitor.can_complete_trip(distance, pos):
                violation = {
                    "type": "battery_insufficient",
                    "battery_pct": self._battery_monitor.percentage,
                    "distance_m": distance,
                }
                self._violations.append(violation)
                self._record_audit("violation", violation)
                raise SafetyViolation(
                    f"Battery too low ({self._battery_monitor.percentage:.0f}%) "
                    f"for {distance:.1f}m trip"
                )

            if self._battery_monitor.percentage < self._policy.min_battery_pct:
                violation = {
                    "type": "battery_below_minimum",
                    "battery_pct": self._battery_monitor.percentage,
                    "min_required": self._policy.min_battery_pct,
                }
                self._violations.append(violation)
                self._record_audit("violation", violation)
                raise SafetyViolation(
                    f"Battery ({self._battery_monitor.percentage:.0f}%) "
                    f"below minimum ({self._policy.min_battery_pct:.0f}%)"
                )

        # --- Speed enforcement ---
        # A SpeedProfile is not applied here: a single move has no elapsed time
        # to ramp over, and elapsed=0 would pin every move at min_speed.
        original_speed = speed
        if not speed:
            # No speed (or 0) means "the adapter's default". Hand the robot an
            # explicit speed so that default can't exceed the policy: the
            # adapter's own default when it is within the limit, else the limit.
            # An adapter whose robot picks its own speed gets the limit.
            default = self._adapter_default_speed()
            limit = self._policy.max_speed
            speed = limit if default is None else min(default, limit)
            if default is not None and default > limit:
                intervention = {
                    "type": "speed_clamped",
                    "requested": None,
                    "default": default,
                    "enforced": speed,
                    "max_allowed": limit,
                }
                self._interventions.append(intervention)
                self._record_audit("intervention", intervention)
                logger.warning(
                    "SAFETY: Default speed %.2f lowered to %.2f m/s (policy: %s)",
                    default, speed, self._policy.name,
                )
        elif speed > self._policy.max_speed:
            speed = self._policy.max_speed
            intervention = {
                "type": "speed_clamped",
                "requested": original_speed,
                "enforced": speed,
                "max_allowed": self._policy.max_speed,
            }
            self._interventions.append(intervention)
            self._record_audit("intervention", intervention)
            logger.warning(
                "SAFETY: Speed clamped from %.2f to %.2f m/s (policy: %s)",
                original_speed, speed, self._policy.name,
            )

        # --- Static collision zone enforcement ---
        for zone in self._policy.collision_zones:
            if self._point_in_zone(x, y, zone):
                violation = {
                    "type": "collision_zone",
                    "requested_position": (x, y),
                    "zone": zone,
                }
                self._violations.append(violation)
                self._record_audit("violation", violation)
                logger.error(
                    "SAFETY: Command REJECTED — position (%.2f, %.2f) is inside "
                    "collision zone %s (policy: %s)",
                    x, y, describe_area(zone), self._policy.name,
                )
                raise SafetyViolation(
                    f"Position ({x:g}, {y:g}) is inside collision zone "
                    f"{describe_area(zone)}"
                )

        # --- Allowed areas: deny by default once any are set ---
        if self.outside_allowed_areas(x, y):
            violation = {
                "type": "outside_allowed_area",
                "requested_position": (x, y),
                "allowed_areas": list(self._policy.allowed_areas),
            }
            self._violations.append(violation)
            self._record_audit("violation", violation)
            logger.error(
                "SAFETY: Command REJECTED — position (%.2f, %.2f) is outside every "
                "allowed area (policy: %s)",
                x, y, self._policy.name,
            )
            raise SafetyViolation(
                f"Position ({x:g}, {y:g}) is outside every allowed area: "
                + ", ".join(describe_area(a) for a in self._policy.allowed_areas)
            )

        # --- SF-07: Dynamic collision zones from WorldState ---
        if self._world_state is not None:
            dynamic_zones = self._get_dynamic_zones()
            for zone in dynamic_zones:
                if self._point_in_zone(x, y, zone):
                    violation = {
                        "type": "dynamic_collision_zone",
                        "requested_position": (x, y),
                        "zone": zone,
                    }
                    self._violations.append(violation)
                    self._record_audit("violation", violation)
                    raise SafetyViolation(
                        f"Position ({x:g}, {y:g}) blocked by dynamic obstacle zone "
                        f"{describe_area(zone)}"
                    )

        # --- Path check: a safe target does not make a safe route ---
        self._check_path(x, y)

        # --- SF-02: Human proximity enforcement ---
        if self._world_state is not None:
            self._check_human_proximity(x, y)

        # --- SF-05: Track commanded position for watchdog ---
        self._last_commanded_position = (x, y)
        self._closest_to_target = None
        self._observe_progress()
        self._note_zones_at_start()
        self._move_start_time = time.time()

        # --- SF-01: Start move timeout timer ---
        self._cancel_move_timer()
        this_move = self._current_move = object()
        self._move_returned = False
        self._move_timer = threading.Timer(
            self._policy.move_timeout, self._on_move_timeout
        )
        self._move_timer.daemon = True
        self._move_timer.start()

        # --- SF-05: Start watchdog timer for periodic odometry check ---
        self._start_move_watchdog()

        # --- A stop during the checks wins: reading the position or asking
        # the planner for a route can take seconds ---
        self._refuse_if_stopped(last_stop, "move")

        # --- All checks passed — forward to robot ---
        self.last_speed = speed
        self.moves_sent += 1
        self._robot.move(x=x, y=y, speed=speed)
        # A move that blocks until arrival leaves the robot at the target:
        # from here on, drifting away by more than the tolerance trips.
        self._observe_progress()
        if self._current_move is this_move:
            self._move_returned = True

    def _refuse_if_stopped(self, last_stop: object, command: str) -> None:
        """Refuse *command* if a stop or cancel came in since *last_stop* was read.

        Called right before the command is sent. A stop after this point
        reaches the adapter next to the command, as a stop mid-move does.
        """
        if self._last_stop is last_stop:
            return
        self._cancel_move_timer()
        self._cancel_watchdog_timer()
        violation = {"type": "stopped_before_start", "command": command}
        self._violations.append(violation)
        self._record_audit("violation", violation)
        logger.warning("SAFETY: %s not sent, a stop came in while it was checked", command)
        raise SafetyViolation(
            f"A stop came in while this {command} was being checked, so it was not sent"
        )

    def _adapter_default_speed(self) -> float | None:
        """The robot's speed for a move sent without one, or None if unknown."""
        value = getattr(self._robot, "default_speed", None)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        if not math.isfinite(value) or value <= 0:
            return None
        return float(value)

    # ------------------------------------------------------------------
    # SF-01: Move timeout
    # ------------------------------------------------------------------

    def _on_move_timeout(self) -> None:
        """Called by Timer when a move exceeds the configured timeout.

        A move that has arrived is over: the robot may be turning, picking or
        driving for somebody else by now, so it is left alone.
        """
        if self._move_returned:
            self._observe_progress()
            closest = self._closest_to_target
            if closest is not None and closest <= ARRIVED_M:
                logger.debug("Move timeout ignored: the robot had reached its target")
                return
        logger.error(
            "SAFETY: Move timeout (%.0fs) — auto-stopping robot %s",
            self._policy.move_timeout, self._robot.robot_id,
        )
        intervention = {
            "type": "move_timeout",
            "timeout_s": self._policy.move_timeout,
            "commanded_position": self._last_commanded_position,
        }
        self._interventions.append(intervention)
        self._record_audit("intervention", intervention)
        try:
            self._stop_robot()
        except Exception as e:
            logger.error("SAFETY: Failed to stop robot on timeout: %s", e)

    def _cancel_move_timer(self) -> None:
        """Cancel any pending move timeout timer."""
        if self._move_timer is not None:
            self._move_timer.cancel()
            self._move_timer = None

    # ------------------------------------------------------------------
    # Rotate with angular speed enforcement
    # ------------------------------------------------------------------

    def rotate(self, angle_rad: float, speed: float | None = None) -> None:
        """Rotate command with angular speed enforcement."""
        last_stop = self._last_stop
        self._reject_bad_numbers("rotate", angle_rad=angle_rad, speed=speed)
        original_speed = speed
        if speed is None:
            # No speed means "the robot's default turn rate", which the enforcer
            # cannot read and may be above the policy. Hand the robot the limit
            # so a turn sent without a speed can't exceed it.
            speed = self._policy.max_angular_speed
        elif abs(speed) > self._policy.max_angular_speed:
            speed = math.copysign(self._policy.max_angular_speed, speed)
            intervention = {
                "type": "angular_speed_clamped",
                "requested": original_speed,
                "enforced": speed,
                "max_allowed": self._policy.max_angular_speed,
            }
            self._interventions.append(intervention)
            self._record_audit("intervention", intervention)
            logger.warning(
                "SAFETY: Angular speed clamped from %.2f to %.2f rad/s (policy: %s)",
                original_speed, speed, self._policy.name,
            )
        self._refuse_if_stopped(last_stop, "rotate")
        self.last_speed = speed
        self._robot.rotate(angle_rad=angle_rad, speed=speed)

    # ------------------------------------------------------------------
    # Stop / cancel
    # ------------------------------------------------------------------

    def stop(self) -> None:
        """Stop is always allowed — safety never prevents stopping.

        A move or rotate still being checked on another thread is refused.
        """
        self._last_stop = object()
        self._cancel_move_timer()
        self._cancel_watchdog_timer()
        self._robot.stop()

    def _stop_robot(self) -> None:
        """Stop the robot on the enforcer's own decision, mid-move.

        Counts as a stop, so a skill with retries does not send the move again.
        """
        self._last_stop = object()
        self._robot.stop()

    def cancel(self) -> None:
        """Cancel is always allowed. It refuses a command still being checked, too."""
        self._last_stop = object()
        self._cancel_move_timer()
        self._cancel_watchdog_timer()
        self._robot.cancel()

    # ------------------------------------------------------------------
    # Gripper pass-throughs
    # ------------------------------------------------------------------

    def gripper_open(self) -> bool:
        return self._robot.gripper_open()

    def gripper_close(self) -> bool:
        return self._robot.gripper_close()

    # ------------------------------------------------------------------
    # State query pass-throughs
    # ------------------------------------------------------------------

    def get_position(self) -> tuple[float, float]:
        return self._robot.get_position()

    def get_position_age(self) -> float | None:
        age = getattr(self._robot, "get_position_age", None)
        return age() if callable(age) else None

    def get_orientation(self) -> float:
        return self._robot.get_orientation()

    def get_health(self) -> dict[str, Any]:
        return self._robot.get_health()

    # ------------------------------------------------------------------
    # Lifecycle pass-throughs
    # ------------------------------------------------------------------

    def connect(self) -> None:
        self._robot.connect()

    def disconnect(self) -> None:
        self._cancel_move_timer()
        self._cancel_watchdog_timer()
        self._robot.disconnect()

    # ------------------------------------------------------------------
    # SF-02: Human proximity enforcement
    # ------------------------------------------------------------------

    def _check_human_proximity(self, target_x: float, target_y: float) -> None:
        """
        Check if any detected humans are too close to the target position.

        Uses WorldState.detected_objects with label 'person' or 'human'.
        """
        ws = self._world_state
        if ws is None:
            return

        human_labels = {"person", "human", "pedestrian"}
        limit = self._policy.human_proximity_limit

        for obj in ws.detected_objects:
            if obj.label.lower() not in human_labels:
                continue
            if not (_is_finite(obj.x) and _is_finite(obj.y)):
                # NaN makes every distance comparison False, so the person
                # would never block anything. Where they are is not known.
                violation = {
                    "type": "human_position_unreadable",
                    "human_position": (obj.x, obj.y),
                    "target_position": (target_x, target_y),
                    "human_id": obj.object_id,
                }
                self._violations.append(violation)
                self._record_audit("violation", violation)
                logger.error(
                    "SAFETY: person %s has no readable position (%r, %r) — "
                    "REJECTING move to (%.2f, %.2f)",
                    obj.object_id, obj.x, obj.y, target_x, target_y,
                )
                raise SafetyViolation(
                    f"The position of person {obj.object_id} is not a number "
                    f"({obj.x!r}, {obj.y!r}), so its distance from ({target_x:g}, "
                    f"{target_y:g}) cannot be checked"
                )
            dist = math.sqrt((obj.x - target_x) ** 2 + (obj.y - target_y) ** 2)
            if dist < limit:
                violation = {
                    "type": "human_proximity",
                    "human_position": (obj.x, obj.y),
                    "target_position": (target_x, target_y),
                    "distance": dist,
                    "limit": limit,
                    "human_id": obj.object_id,
                }
                self._violations.append(violation)
                self._record_audit("violation", violation)
                logger.error(
                    "SAFETY: Human detected %.2fm from target (limit: %.2fm) — "
                    "REJECTING move to (%.2f, %.2f)",
                    dist, limit, target_x, target_y,
                )
                raise SafetyViolation(
                    f"Human detected {dist:.2f}m from target position "
                    f"({target_x}, {target_y}) — minimum distance is {limit}m"
                )

    # ------------------------------------------------------------------
    # SF-03: ESCALATE recovery
    # ------------------------------------------------------------------

    def escalate(self, reason: str, context: dict[str, Any] | None = None) -> bool:
        """
        Trigger an escalation: stop robot, send webhook, wait for human ACK.

        Returns True if human acknowledged within timeout, False otherwise.
        A move or rotate still being checked on another thread is refused, as
        with stop(). The position is None when it cannot be read: a person is
        asked all the same.

        When the stop itself fails, the webhook still goes out, with
        ``stop_error`` and ``may_still_be_moving: True``, and the stop error is
        raised without waiting for a person, so the caller can try something
        else, such as the robot's emergency stop.
        """
        stop_error: Exception | None = None
        try:
            self.stop()
        except Exception as e:
            stop_error = e
            logger.critical(
                "SAFETY: Stop failed during an escalation, the robot may still be moving: %s", e,
            )
        else:
            self._escalation_pending = True
            self._escalation_event.clear()

        position: tuple[float, float] | None = None
        try:
            position = self._robot.get_position()
        except Exception as e:
            logger.warning("SAFETY: Escalating without a position, it cannot be read: %s", e)

        escalation_data = {
            "type": "escalation",
            "reason": reason,
            "robot_id": self._robot.robot_id,
            "position": position,
            "context": context or {},
        }
        if stop_error is not None:
            escalation_data["stop_error"] = str(stop_error) or type(stop_error).__name__
            escalation_data["may_still_be_moving"] = True

        self._record_audit("escalation", escalation_data)

        if stop_error is not None:
            if self._webhook_emitter is not None:
                try:
                    self._webhook_emitter.emit("safety_escalation", **escalation_data)
                except Exception as e:
                    logger.error("SAFETY: Escalation webhook failed: %s", e)
            raise stop_error

        seconds = self._policy.escalation_timeout
        wait = "no timeout" if seconds is None else f"timeout: {seconds:.0f}s"

        # Send webhook notification
        if self._webhook_emitter is not None:
            self._webhook_emitter.emit("safety_escalation", **escalation_data)
            logger.warning(
                "SAFETY ESCALATION: %s — webhook sent, waiting for human ACK "
                "(%s)", reason, wait,
            )
        else:
            logger.warning(
                "SAFETY ESCALATION: %s — no webhook configured, "
                "waiting for programmatic ACK (%s)",
                reason, wait,
            )

        # Wait for human acknowledgment
        acked = self._escalation_event.wait(timeout=self._policy.escalation_timeout)
        self._escalation_pending = False

        if acked:
            self._record_audit("escalation_ack", {"reason": reason})
            logger.info("SAFETY: Escalation acknowledged — resuming")
            return True
        else:
            self._record_audit("escalation_timeout", {
                "reason": reason,
                "timeout_s": self._policy.escalation_timeout,
            })
            logger.error("SAFETY: Escalation timed out — robot remains stopped")
            return False

    def acknowledge_escalation(self) -> None:
        """Human operator acknowledges the escalation, allowing robot to resume."""
        self._escalation_event.set()

    @property
    def is_escalation_pending(self) -> bool:
        return self._escalation_pending

    # ------------------------------------------------------------------
    # SF-04: Audit log persistence
    # ------------------------------------------------------------------

    def _record_audit(self, event_type: str, details: dict[str, Any]) -> None:
        """Record an audit entry and persist to StateStore if available."""
        entry = SafetyAuditEntry(
            event_type=event_type,
            robot_id=self._robot.robot_id,
            details=details,
            policy_name=self._policy.name,
        )
        self._audit_log.append(entry)

        # Persist to StateStore
        if self._state_store is not None:
            try:
                existing = self._state_store.get("safety_audit_log", [])
                existing.append(entry.to_dict())
                self._state_store.set("safety_audit_log", existing)
            except Exception as e:
                logger.warning("Failed to persist audit entry: %s", e)

    # ------------------------------------------------------------------
    # SF-05: Runtime watchdog — odometry divergence detection
    # ------------------------------------------------------------------

    def _start_move_watchdog(self) -> None:
        """Start the periodic watchdog timer after a move command."""
        self._cancel_watchdog_timer()
        self._watchdog_active = True
        self._watchdog_read_failing = False
        self._reschedule_watchdog()

    def _cancel_watchdog_timer(self) -> None:
        """Cancel any pending watchdog timer."""
        self._watchdog_active = False
        if self._watchdog_timer is not None:
            self._watchdog_timer.cancel()
            self._watchdog_timer = None

    def _reschedule_watchdog(self) -> None:
        """Schedule the next watchdog check using threading.Timer."""
        if not self._watchdog_active:
            return
        # The timer holds the enforcer only weakly. A strong reference here
        # re-armed itself every interval forever, so an enforcer nobody
        # holds any more was never freed and kept polling its robot. Its
        # move timeout (SF-01) still holds it until that fires or is
        # cancelled, so the watchdog runs at least that long after a move.
        self._watchdog_timer = threading.Timer(
            self._policy.watchdog_interval, _watchdog_tick,
            args=(weakref.ref(self),),
        )
        self._watchdog_timer.daemon = True
        self._watchdog_timer.start()

    def end_watch_if_arrived(self) -> bool:
        """End the watch on the last move if the robot is at its target.

        Ends the move timeout, the watchdog and the drive-time zone check
        without stopping the robot. For a caller that is done with a move
        and must not stop what somebody else does with the robot next. While
        move() is still running, after it failed, or when the robot is more
        than 0.5 m from the target or cannot say where it is, nothing changes
        and the result is False.
        """
        if not self._move_returned or self._last_commanded_position is None:
            return False
        target = self._last_commanded_position
        try:
            here = self._robot.get_position()
            distance = math.hypot(here[0] - target[0], here[1] - target[1])
        except Exception as e:
            logger.debug("Could not read whether the robot has arrived: %s", e)
            return False
        if not distance <= ARRIVED_M:
            return False
        self._cancel_move_timer()
        self._cancel_watchdog_timer()
        return True

    def _observe_progress(self) -> None:
        """Note how close the robot is to its target now, if it can say."""
        try:
            self._divergence(self._robot.get_position())
        except Exception as e:  # a position read must never fail a move
            logger.debug("Watchdog could not read the position: %s", e)

    def _divergence(self, actual: tuple[float, float]) -> float:
        """
        How far *actual* has fallen back from the closest approach to the
        commanded position, in metres.

        Measured against the distance left to the target, a robot driving
        to a goal 5 m away was "diverged" by 5 m the moment it set off, and
        any move that still had more than watchdog_tolerance to go at the
        first check was stopped mid-way. A robot making progress gets
        closer, so this stays at 0; once it has arrived, it is the
        distance it has drifted off the target.

        A reading that is not two finite numbers (odometry not in yet, a
        NaN from the driver) returns NaN and leaves the closest approach
        alone: stored, a NaN would make every later comparison False and
        turn the check off for the rest of the move.
        """
        assert self._last_commanded_position is not None
        cx, cy = self._last_commanded_position
        dist = math.sqrt((actual[0] - cx) ** 2 + (actual[1] - cy) ** 2)
        if not math.isfinite(dist):
            return math.nan
        closest = self._closest_to_target
        if closest is None or dist < closest:
            self._closest_to_target = closest = dist
        return dist - closest

    def _watchdog_check(self) -> None:
        """
        Timer callback: compare actual odometry vs commanded position.

        If the robot has fallen back from its closest approach to the
        commanded position by more than the tolerance (see _divergence),
        stop the robot, record audit,
        and raise SafetyViolation. Otherwise, reschedule for the next check.

        If the position cannot be read, or reads as NaN or infinity, this
        check is skipped and the next one is still scheduled: one failed
        read must not end the checks for the rest of the move.
        """
        if self._last_commanded_position is None:
            self._reschedule_watchdog()
            return

        try:
            actual = self._robot.get_position()
            dist = self._divergence(actual)
            if not math.isfinite(dist):
                raise ValueError(f"position {actual!r} is not two finite numbers")
        except Exception as e:
            if not self._watchdog_read_failing:
                self._watchdog_read_failing = True
                logger.warning(
                    "Watchdog could not read the position, so this check is "
                    "skipped; trying again every %gs: %s",
                    self._policy.watchdog_interval, e,
                )
            self._reschedule_watchdog()
            return
        self._watchdog_read_failing = False

        if self._policy.check_zones_during_move:
            self._check_zones_now(actual)
            self._check_position_age(actual)

        if not dist <= self._policy.watchdog_tolerance:
            self._watchdog_triggered_count += 1
            logger.error(
                "SAFETY WATCHDOG: Position divergence %.2fm exceeds tolerance "
                "%.2fm — E-STOP triggered",
                dist, self._policy.watchdog_tolerance,
            )
            self._stop_robot()
            self._cancel_move_timer()
            intervention = {
                "type": "watchdog_triggered",
                "divergence_m": dist,
                "tolerance_m": self._policy.watchdog_tolerance,
                "commanded": self._last_commanded_position,
                "actual": actual,
            }
            self._interventions.append(intervention)
            self._record_audit("watchdog_triggered", intervention)
            self._watchdog_active = False
            raise SafetyViolation(
                f"Divergence {dist:.2f}m > tolerance "
                f"{self._policy.watchdog_tolerance}m"
            )

        self._reschedule_watchdog()

    # ------------------------------------------------------------------
    # Drive-time zone check (policy.check_zones_during_move)
    # ------------------------------------------------------------------

    def _zone_state(self, position: Any) -> tuple[set[int], bool] | None:
        """The collision zones *position* is in and whether it is outside
        every allowed area, or None if it is not two finite numbers."""
        try:
            x, y = float(position[0]), float(position[1])
        except Exception:
            return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        inside = {
            i for i, zone in enumerate(self._policy.collision_zones)
            if self._point_in_zone(x, y, zone)
        }
        return inside, self.outside_allowed_areas(x, y)

    def _note_zones_at_start(self) -> None:
        """Remember where the robot starts, so starting in a zone never trips.

        If the position cannot be read, the first good read on a watchdog
        tick takes its place.
        """
        self._zones_at_start = None
        self._outside_areas_at_start = None
        if not self._policy.check_zones_during_move:
            return
        try:
            state = self._zone_state(self._robot.get_position())
        except Exception as e:  # a position read must never fail a move
            logger.warning("Drive-time zone check could not read the start position: %s", e)
            return
        if state is not None:
            self._zones_at_start, self._outside_areas_at_start = state

    def _check_zones_now(self, actual: Any) -> None:
        """Stop the robot if *actual* has entered a collision zone or left
        every allowed area since the move started."""
        state = self._zone_state(actual)
        if state is None:
            logger.warning(
                "Drive-time zone check skipped: position %r is not two finite numbers",
                actual,
            )
            return
        inside, outside = state
        if self._zones_at_start is None:
            self._zones_at_start, self._outside_areas_at_start = inside, outside
            return
        # A zone left once is no longer exempt: coming back in trips.
        self._zones_at_start &= inside
        if not outside:
            self._outside_areas_at_start = False
        entered = sorted(inside - self._zones_at_start)
        position = (float(actual[0]), float(actual[1]))
        if entered:
            zone = self._policy.collision_zones[entered[0]]
            record: dict[str, Any] = {
                "type": "zone_entered_during_move",
                "position": position,
                "zone": zone,
                "commanded": self._last_commanded_position,
            }
            message = (
                f"Robot entered collision zone {describe_area(zone)} during the move, "
                f"at ({position[0]:g}, {position[1]:g}) by odometry"
            )
        elif outside and not self._outside_areas_at_start:
            record = {
                "type": "left_allowed_area_during_move",
                "position": position,
                "allowed_areas": list(self._policy.allowed_areas),
                "commanded": self._last_commanded_position,
            }
            message = (
                f"Robot left every allowed area during the move, "
                f"at ({position[0]:g}, {position[1]:g}) by odometry"
            )
        else:
            return
        self._drive_time_stop(record, message)

    def _check_position_age(self, actual: Any) -> None:
        """Stop the robot if its position is too old to check zones with.

        An adapter that keeps the last position it was sent goes on returning
        it after its data stream stops, so every check would see the same
        safe point while the robot drives on. An adapter that does not say
        how old its position is is not checked.
        """
        if not (self._policy.collision_zones or self._policy.allowed_areas):
            return
        try:
            age = self.get_position_age()
        except Exception as e:
            logger.warning("Drive-time zone check could not read the position's age: %s", e)
            return
        if isinstance(age, bool) or not isinstance(age, (int, float)):
            return
        limit = max(POSITION_STALE_MIN_S, 2 * self._policy.watchdog_interval)
        if not age > limit:
            return
        self._drive_time_stop(
            {
                "type": "position_stale_during_move",
                "position": actual,
                "position_age_s": round(float(age), 3),
                "limit_s": limit,
                "commanded": self._last_commanded_position,
            },
            f"The robot has not reported a new position for {age:.1f} s "
            f"(limit {limit:g} s), so its zones cannot be checked",
        )

    def _drive_time_stop(self, record: dict[str, Any], message: str) -> None:
        """Stop the robot mid-move, record why, and raise SafetyViolation."""
        self.last_drive_time_trip = dict(record, message=message)
        self.drive_time_trips += 1
        logger.error("SAFETY: %s — stopping robot (policy: %s)", message, self._policy.name)
        try:
            self._stop_robot()
        finally:
            self._cancel_move_timer()
            self._watchdog_active = False
            self._violations.append(dict(record, message=message))
            self._interventions.append(record)
            self._record_audit("intervention", record)
        raise SafetyViolation(message)

    def check_watchdog(self) -> dict[str, Any] | None:
        """
        Compare actual odometry position against last commanded position.

        ``divergence_m`` is how far the robot has fallen back from its
        closest approach to that position (see _divergence), so a robot
        still on its way is not stopped. Returns a dict with divergence
        info, or None if everything is OK.
        Calls stop() if divergence exceeds watchdog_tolerance.
        """
        if self._last_commanded_position is None:
            return None

        actual = self._robot.get_position()
        divergence = self._divergence(actual)

        result = {
            "commanded": self._last_commanded_position,
            "actual": actual,
            "divergence_m": divergence,
            "tolerance_m": self._policy.watchdog_tolerance,
            "ok": divergence <= self._policy.watchdog_tolerance,
        }

        if not result["ok"]:
            self._watchdog_triggered_count += 1
            logger.error(
                "SAFETY WATCHDOG: Position divergence %.2fm exceeds tolerance "
                "%.2fm — E-STOP triggered",
                divergence, self._policy.watchdog_tolerance,
            )
            intervention = {
                "type": "watchdog_estop",
                "divergence_m": divergence,
                "tolerance_m": self._policy.watchdog_tolerance,
                "commanded": self._last_commanded_position,
                "actual": actual,
            }
            self._interventions.append(intervention)
            self._record_audit("watchdog_triggered", intervention)
            self._stop_robot()
            self._cancel_move_timer()
            self._cancel_watchdog_timer()

        return result

    def start_watchdog(self, interval: float | None = None) -> threading.Timer:
        """
        Start a periodic watchdog that checks odometry vs commanded position.

        Args:
            interval: Check interval in seconds. Defaults to policy watchdog_interval.

        Returns the Timer object so the caller can cancel it.
        """
        if interval is not None:
            self._policy.watchdog_interval = _check_seconds(interval, "interval")
        self._watchdog_active = True

        def _watchdog_loop() -> None:
            while self._watchdog_active:
                self.check_watchdog()
                time.sleep(self._policy.watchdog_interval)

        t = threading.Thread(target=_watchdog_loop, daemon=True)
        t.start()
        return t  # type: ignore[return-value]

    def stop_watchdog(self) -> None:
        """Stop the periodic watchdog."""
        self._cancel_watchdog_timer()

    @property
    def watchdog_triggered_count(self) -> int:
        """Number of times the watchdog has triggered an E-STOP."""
        return self._watchdog_triggered_count

    # ------------------------------------------------------------------
    # SF-07: Dynamic collision zones from WorldState
    # ------------------------------------------------------------------

    def route_fault(self, x: float, y: float) -> dict[str, Any] | None:
        """
        Return what is wrong with the route to (x, y), or None if it is clear.

        The answer is ``{"zone": <first zone entered>}`` or
        ``{"left_at": (x, y)}``, the point where the route leaves the allowed
        areas. The route is the planner's when the adapter plans its own,
        otherwise the straight line from the current position. With no zones
        and no allowed areas no route is fetched. Raises SafetyViolation when
        the route is needed and cannot be known: no plan came back, or the
        position is unreadable.
        """
        zones = list(self._policy.collision_zones)
        if self._world_state is not None:
            zones += self._get_dynamic_zones()
        areas = self._policy.allowed_areas
        if not zones and not areas:
            return None
        if getattr(self._robot, "plans_own_path", False) is True:
            route = self._planned_route(x, y)
        else:
            route = [self._read_position(), (x, y)]
        for start, end in zip(route, route[1:], strict=False):
            for zone in zones:
                if segment_enters_zone(start, end, zone):
                    return {"zone": zone}
        left_at = route_leaves_areas(route, areas)
        return None if left_at is None else {"left_at": left_at}

    def _planned_route(self, x: float, y: float) -> list[tuple[float, float]]:
        """The adapter's planned route as finite points, or SafetyViolation."""
        try:
            route = [(float(px), float(py)) for px, py in self._robot.plan_path(x, y)]
        except Exception as exc:
            self._reject_path(f"Cannot check the route: no plan from the robot ({exc})")
        if not route:
            self._reject_path("Cannot check the route: the planner returned an empty path")
        if not all(math.isfinite(v) for point in route for v in point):
            self._reject_path("Cannot check the route: the plan has non-finite points")
        return route

    def outside_allowed_areas(self, x: float, y: float) -> bool:
        """True if allowed areas are set and (x, y) is in none of them."""
        areas = self._policy.allowed_areas
        return bool(areas) and not any(self._point_in_zone(x, y, a) for a in areas)

    def _read_position(self) -> tuple[float, float]:
        """Current position as two finite floats, or SafetyViolation."""
        try:
            px, py = self._robot.get_position()
            start = (float(px), float(py))
        except Exception as exc:
            self._reject_path(f"Cannot check the route: position unavailable ({exc})")
        if not all(math.isfinite(v) for v in start):
            self._reject_path(f"Cannot check the route: position is {start}")
        return start

    def _reject_path(self, message: str) -> NoReturn:
        violation = {"type": "path_unchecked", "reason": message}
        self._violations.append(violation)
        self._record_audit("violation", violation)
        raise SafetyViolation(message)

    def move_problem(
        self, x: float, y: float, start: tuple[float, float] | None = None
    ) -> str | None:
        """Why move(x, y) would be refused by the zones, or None. Moves nothing.

        Checks the target against the no-go zones, the allowed areas and the
        dynamic zones, then the straight route from *start* (default: the
        current position), with the same wording move() uses. Records no
        violation. On an adapter that plans its own route the route is not
        checked here: only move() asks the planner for it. Battery and human
        proximity are not checked either.
        """
        violation = self.move_violation(x, y, start)
        return None if violation is None else violation["message"]

    def move_violation(
        self, x: float, y: float, start: tuple[float, float] | None = None
    ) -> dict[str, Any] | None:
        """The violation move(x, y) would record, or None. Moves nothing.

        Same checks as :meth:`move_problem`; the dict has the ``type`` and
        fields move() would record (``zone``, ``allowed_areas``, ``start``,
        ...) plus ``message``, the text :meth:`move_problem` returns. Nothing
        is recorded.
        """
        target = (x, y)
        for name, value in (("x", x), ("y", y)):
            if not math.isfinite(value):
                detail = f"{name} must be a finite number, got {value!r}"
                return {
                    "type": "invalid_command", "command": "move", "detail": detail,
                    "message": f"Invalid move command: {detail}",
                }
        for zone in self._policy.collision_zones:
            if self._point_in_zone(x, y, zone):
                return {
                    "type": "collision_zone", "requested_position": target, "zone": zone,
                    "message": (
                        f"Position ({x:g}, {y:g}) is inside collision zone {describe_area(zone)}"
                    ),
                }
        areas = self._policy.allowed_areas
        if self.outside_allowed_areas(x, y):
            return {
                "type": "outside_allowed_area", "requested_position": target,
                "allowed_areas": list(areas),
                "message": f"Position ({x:g}, {y:g}) is outside every allowed area: "
                + ", ".join(describe_area(a) for a in areas),
            }
        zones = list(self._policy.collision_zones)
        if self._world_state is not None:
            fault = self._unreadable_obstacle()
            if fault is not None:
                return dict(fault, requested_position=target)
            dynamic = self._get_dynamic_zones()
            for zone in dynamic:
                if self._point_in_zone(x, y, zone):
                    return {
                        "type": "dynamic_collision_zone", "requested_position": target,
                        "zone": zone,
                        "message": (
                            f"Position ({x:g}, {y:g}) blocked by dynamic obstacle zone "
                            f"{describe_area(zone)}"
                        ),
                    }
            zones += dynamic
        if (not zones and not areas) or getattr(self._robot, "plans_own_path", False) is True:
            return None
        if start is None:
            px, py = self._robot.get_position()
            start = (float(px), float(py))
        route_text = f"({start[0]:g}, {start[1]:g}) to ({x:g}, {y:g})"
        for zone in zones:
            if segment_enters_zone(start, target, zone):
                return {
                    "type": "collision_zone_path", "zone": zone,
                    "start": start, "requested_position": target,
                    "message": (
                        f"Path from {route_text} crosses collision zone {describe_area(zone)}"
                    ),
                }
        left_at = route_leaves_areas([start, target], areas)
        if left_at is not None:
            return {
                "type": "allowed_area_path", "left_at": left_at, "allowed_areas": list(areas),
                "start": start, "requested_position": target,
                "message": (
                    f"Path from {route_text} leaves the allowed areas at "
                    f"({left_at[0]:g}, {left_at[1]:g}): "
                    + ", ".join(describe_area(a) for a in areas)
                ),
            }
        return None

    def _check_path(self, x: float, y: float) -> None:
        """Refuse a move whose route enters a zone or leaves the allowed areas."""
        fault = self.route_fault(x, y)
        if fault is None:
            return
        start = self._read_position()
        route_text = f"({start[0]:g}, {start[1]:g}) to ({x:g}, {y:g})"
        violation: dict[str, Any]
        if "zone" in fault:
            zone = fault["zone"]
            violation = {"type": "collision_zone_path", "zone": zone}
            problem = f"crosses collision zone {describe_area(zone)}"
        else:
            px, py = fault["left_at"]
            areas = self._policy.allowed_areas
            violation = {
                "type": "allowed_area_path",
                "left_at": (px, py),
                "allowed_areas": list(areas),
            }
            problem = (
                f"leaves the allowed areas at ({px:g}, {py:g}): "
                + ", ".join(describe_area(a) for a in areas)
            )
        violation.update(start=start, requested_position=(x, y))
        self._violations.append(violation)
        self._record_audit("violation", violation)
        logger.error(
            "SAFETY: Command REJECTED — route %s %s (policy: %s)",
            route_text, problem, self._policy.name,
        )
        raise SafetyViolation(f"Path from {route_text} {problem}")

    def _get_dynamic_zones(self) -> list[dict[str, float]]:
        """
        Convert WorldState obstacles into rectangular collision zones.

        Each obstacle at (x, y) with radius r becomes a zone:
            x_min=x-r, x_max=x+r, y_min=y-r, y_max=y+r

        Raises SafetyViolation, recorded, when an obstacle's position or
        radius is not a finite number or the radius is negative: such a zone
        would block nothing, or block with a meaningless reason.
        """
        ws = self._world_state
        if ws is None:
            return []

        fault = self._unreadable_obstacle()
        if fault is not None:
            record = {k: v for k, v in fault.items() if k != "message"}
            self._violations.append(record)
            self._record_audit("violation", record)
            logger.error("SAFETY: %s (policy: %s)", fault["message"], self._policy.name)
            raise SafetyViolation(fault["message"])

        zones = []
        for obs in ws.obstacles:
            zones.append({
                "x_min": obs.x - obs.radius,
                "x_max": obs.x + obs.radius,
                "y_min": obs.y - obs.radius,
                "y_max": obs.y + obs.radius,
                "dynamic": True,
                "source": obs.source,
            })
        return zones

    def _unreadable_obstacle(self) -> dict[str, Any] | None:
        """The first WorldState obstacle whose zone cannot be drawn, or None."""
        ws = self._world_state
        if ws is None:
            return None
        for obs in ws.obstacles:
            x, y, r = obs.x, obs.y, obs.radius
            if _is_finite(x) and _is_finite(y) and _is_finite(r) and r >= 0:
                continue
            source = getattr(obs, "source", "unknown")
            violation = {
                "type": "dynamic_obstacle_unreadable",
                "obstacle": {"x": x, "y": y, "radius": r, "source": source},
                "message": (
                    f"An obstacle from {source} has position ({x!r}, {y!r}) and "
                    f"radius {r!r}, so the zone around it cannot be checked"
                ),
            }
            return violation
        return None

    def _own_policy(self) -> None:
        """Copy a built-in policy before editing it, so no other robot sees the edit."""
        if self._policy is POLICY_REGISTRY.get(self._policy.name):
            self._policy = copy.copy(self._policy)
            self._policy.collision_zones = list(self._policy.collision_zones)

    def add_collision_zone(self, zone: dict[str, float]) -> None:
        """Add a collision zone at runtime (SF-07).

        Raises ``ValueError`` for a zone with min > max or a bound that is
        not a number, rather than add a zone that blocks nothing.
        """
        check_area(zone, "collision zone")
        self._own_policy()
        self._policy.collision_zones.append(zone)
        self._record_audit("zone_added", zone)
        logger.info("SAFETY: Added collision zone: %s", describe_area(zone))

    def remove_collision_zone(self, index: int) -> dict[str, float] | None:
        """Remove a collision zone by index."""
        if 0 <= index < len(self._policy.collision_zones):
            self._own_policy()
            removed = self._policy.collision_zones.pop(index)
            self._record_audit("zone_removed", removed)
            return removed
        return None

    def update_world_state(self, world_state: Any) -> None:
        """Update the WorldState used for dynamic checks (SF-07)."""
        self._world_state = world_state

    # ------------------------------------------------------------------
    # SF-10: Battery-aware safety
    # ------------------------------------------------------------------

    def set_battery_monitor(self, monitor: Any) -> None:
        """Attach a BatteryMonitor for battery-aware safety checks."""
        self._battery_monitor = monitor

    def check_battery(self, distance_m: float = 0.0) -> dict[str, Any]:
        """
        Check battery status.

        Returns a dict with battery info and whether the task is allowed.
        """
        if self._battery_monitor is None:
            return {"available": True, "reason": "no_monitor"}

        pos = self._robot.get_position()
        can_trip = self._battery_monitor.can_complete_trip(distance_m, pos)
        above_min = self._battery_monitor.percentage >= self._policy.min_battery_pct

        return {
            "available": can_trip and above_min,
            "battery_pct": self._battery_monitor.percentage,
            "estimated_range_m": self._battery_monitor.estimated_range_m,
            "can_complete_trip": can_trip,
            "above_minimum": above_min,
            "min_required_pct": self._policy.min_battery_pct,
            "status": self._battery_monitor.status,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _reject_bad_numbers(self, command: str, **values: float | None) -> None:
        """Refuse NaN/inf inputs: NaN slips past every ``>`` and zone check.

        Only a speed may be None: it means "the adapter's default".
        """
        for name, value in values.items():
            if value is None and name == "speed":
                continue
            try:
                ok = math.isfinite(value)
            except (TypeError, OverflowError):
                ok = False
            if not ok:
                self._reject_bad_value(command, f"{name} must be a finite number, got {value!r}")

    def _reject_bad_value(self, command: str, detail: str) -> None:
        violation = {"type": "invalid_command", "command": command, "detail": detail}
        self._violations.append(violation)
        self._record_audit("violation", violation)
        logger.error("SAFETY: Command REJECTED — %s %s (policy: %s)",
                     command, detail, self._policy.name)
        raise SafetyViolation(f"Invalid {command} command: {detail}")

    @staticmethod
    def _point_in_zone(x: float, y: float, zone: dict[str, float]) -> bool:
        """Check if (x, y) falls inside a zone, edges included."""
        if "points" in zone:
            return point_in_polygon((x, y), polygon_points(zone))
        x_min = zone.get("x_min", float("-inf"))
        x_max = zone.get("x_max", float("inf"))
        y_min = zone.get("y_min", float("-inf"))
        y_max = zone.get("y_max", float("inf"))
        return x_min <= x <= x_max and y_min <= y <= y_max

    @property
    def violations(self) -> list[dict[str, Any]]:
        """All safety violations logged during this session."""
        return list(self._violations)

    @property
    def interventions(self) -> list[dict[str, Any]]:
        """All safety interventions (speed clamping, timeout, etc.)."""
        return list(self._interventions)

    @property
    def robot_id(self) -> str:
        return self._robot.robot_id

    def __repr__(self) -> str:
        return f"<SafetyEnforcer robot={self._robot.robot_id!r} policy={self._policy.name!r}>"


# ---------------------------------------------------------------------------
# SF-12: Formal Constraint Export (TLA+ / UPPAAL)
# ---------------------------------------------------------------------------

class FormalConstraintExporter:
    """
    Exports a SafetyPolicy as formal verification specs.

    Generates:
        - TLA+ specification for model checking
        - UPPAAL timed automaton XML for temporal verification

    These artifacts satisfy grant committees that require formal verification.

    Usage:
        exporter = FormalConstraintExporter(policy)
        tla_spec = exporter.to_tlaplus()
        uppaal_xml = exporter.to_uppaal()
    """

    def __init__(self, policy: SafetyPolicy) -> None:
        self._policy = policy

    def _rectangle_zones(self) -> None:
        # Both formats describe zones as x/y bounds. A polygon read as bounds
        # would export as the whole plane (TLA+) or a point (UPPAAL).
        for zone in self._policy.collision_zones:
            if "points" in zone:
                raise ValueError(
                    f"collision zone {describe_area(zone)} is a polygon; the TLA+ and "
                    "UPPAAL exports support rectangle zones only"
                )

    def to_tlaplus(self) -> str:
        """Generate a TLA+ specification from the safety policy."""
        self._rectangle_zones()
        p = self._policy
        zones_tla = "{"
        for i, z in enumerate(p.collision_zones):
            zones_tla += (
                f'\n    [x_min |-> {z.get("x_min", "-Infinity")}, '
                f'x_max |-> {z.get("x_max", "Infinity")}, '
                f'y_min |-> {z.get("y_min", "-Infinity")}, '
                f'y_max |-> {z.get("y_max", "Infinity")}]'
            )
            if i < len(p.collision_zones) - 1:
                zones_tla += ","
        zones_tla += "\n  }" if p.collision_zones else "}"

        return f"""---- MODULE SafetyPolicy_{p.name} ----
\\* Auto-generated from APYROBO SafetyPolicy: {p.name}
\\* Generated for formal verification of safety constraints.

EXTENDS Integers, Reals, Sequences

CONSTANTS
    MaxSpeed,           \\* {p.max_speed} m/s
    MaxAngularSpeed,    \\* {p.max_angular_speed} rad/s
    HumanProximityLimit,\\* {p.human_proximity_limit} m
    MoveTimeout,        \\* {p.move_timeout} s
    WatchdogTolerance,  \\* {p.watchdog_tolerance} m
    MinBatteryPct       \\* {p.min_battery_pct} %

VARIABLES
    robotPos,       \\* <<x, y>> current robot position
    robotSpeed,     \\* current linear speed (m/s)
    angularSpeed,   \\* current angular speed (rad/s)
    batteryPct,     \\* current battery percentage
    moveActive,     \\* whether a move command is active
    moveStartTime,  \\* when the current move started
    commandedPos,   \\* target position of current move
    humans          \\* set of <<x, y>> positions of detected humans

CollisionZones == {zones_tla}

\\* --- Safety Invariants ---

SpeedInvariant ==
    /\\ robotSpeed <= MaxSpeed
    /\\ robotSpeed >= 0

AngularSpeedInvariant ==
    /\\ angularSpeed <= MaxAngularSpeed
    /\\ angularSpeed >= -MaxAngularSpeed

CollisionFreedom ==
    \\A zone \\in CollisionZones :
        ~(zone.x_min <= robotPos[1] /\\ robotPos[1] <= zone.x_max
          /\\ zone.y_min <= robotPos[2] /\\ robotPos[2] <= zone.y_max)

HumanSafety ==
    \\A h \\in humans :
        Sqrt((robotPos[1] - h[1])^2 + (robotPos[2] - h[2])^2)
            >= HumanProximityLimit

MoveTimeoutSafety ==
    moveActive =>
        (CurrentTime - moveStartTime) <= MoveTimeout

BatterySafety ==
    moveActive => batteryPct >= MinBatteryPct

WatchdogSafety ==
    moveActive =>
        Sqrt((robotPos[1] - commandedPos[1])^2
           + (robotPos[2] - commandedPos[2])^2)
            <= WatchdogTolerance

\\* --- Combined Safety Property ---

SafetyInvariant ==
    /\\ SpeedInvariant
    /\\ AngularSpeedInvariant
    /\\ CollisionFreedom
    /\\ HumanSafety
    /\\ MoveTimeoutSafety
    /\\ BatterySafety
    /\\ WatchdogSafety

====
"""

    def to_uppaal(self) -> str:
        """Generate a UPPAAL timed automaton XML from the safety policy."""
        self._rectangle_zones()
        p = self._policy
        zones_xml = ""
        for i, z in enumerate(p.collision_zones):
            zones_xml += (
                f'    <zone id="z{i}" '
                f'x_min="{z.get("x_min", 0)}" x_max="{z.get("x_max", 0)}" '
                f'y_min="{z.get("y_min", 0)}" y_max="{z.get("y_max", 0)}"/>\n'
            )

        return f"""<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE nta PUBLIC '-//Uppaal Team//DTD Flat System 1.1//EN'
    'http://www.it.uu.se/research/group/darts/uppaal/flat-1_2.dtd'>
<!-- Auto-generated from APYROBO SafetyPolicy: {p.name} -->
<nta>
  <declaration>
// Safety policy constants
const double MAX_SPEED = {p.max_speed};
const double MAX_ANGULAR_SPEED = {p.max_angular_speed};
const double HUMAN_PROXIMITY_LIMIT = {p.human_proximity_limit};
const int MOVE_TIMEOUT = {int(p.move_timeout)};
const double WATCHDOG_TOLERANCE = {p.watchdog_tolerance};
const double MIN_BATTERY_PCT = {p.min_battery_pct};

// Robot state
double robot_x, robot_y;
double robot_speed;
double angular_speed;
double battery_pct;
clock move_clock;
bool move_active;
  </declaration>

  <template>
    <name>SafetyEnforcer</name>
    <declaration>
// Local declarations
    </declaration>

    <location id="idle" x="0" y="0">
      <name>Idle</name>
      <label kind="invariant">!move_active</label>
    </location>

    <location id="moving" x="200" y="0">
      <name>Moving</name>
      <label kind="invariant">
        move_active &amp;&amp;
        move_clock &lt;= {int(p.move_timeout)} &amp;&amp;
        robot_speed &lt;= {p.max_speed} &amp;&amp;
        battery_pct &gt;= {p.min_battery_pct}
      </label>
    </location>

    <location id="stopped" x="400" y="0">
      <name>EmergencyStopped</name>
    </location>

    <init ref="idle"/>

    <transition>
      <source ref="idle"/>
      <target ref="moving"/>
      <label kind="guard">battery_pct &gt;= {p.min_battery_pct}</label>
      <label kind="assignment">move_active = true, move_clock = 0</label>
    </transition>

    <transition>
      <source ref="moving"/>
      <target ref="idle"/>
      <label kind="guard">true</label>
      <label kind="assignment">move_active = false</label>
    </transition>

    <transition>
      <source ref="moving"/>
      <target ref="stopped"/>
      <label kind="guard">move_clock &gt;= {int(p.move_timeout)}</label>
      <label kind="assignment">move_active = false, robot_speed = 0</label>
    </transition>

    <transition>
      <source ref="moving"/>
      <target ref="stopped"/>
      <label kind="guard">battery_pct &lt; {p.min_battery_pct}</label>
      <label kind="assignment">move_active = false, robot_speed = 0</label>
    </transition>

    <transition>
      <source ref="stopped"/>
      <target ref="idle"/>
      <label kind="assignment">robot_speed = 0</label>
    </transition>
  </template>

  <system>
    system SafetyEnforcer;
  </system>

  <queries>
    <query>
      <formula>A[] (robot_speed &lt;= {p.max_speed})</formula>
      <comment>Speed never exceeds maximum</comment>
    </query>
    <query>
      <formula>A[] (move_active imply move_clock &lt;= {int(p.move_timeout)})</formula>
      <comment>Move always terminates within timeout</comment>
    </query>
    <query>
      <formula>A[] (move_active imply battery_pct &gt;= {p.min_battery_pct})</formula>
      <comment>Robot never moves with insufficient battery</comment>
    </query>
  </queries>
</nta>
"""

    def to_dict(self) -> dict[str, Any]:
        """Export the policy constraints as a structured dict."""
        p = self._policy
        return {
            "policy_name": p.name,
            "constraints": {
                "max_speed_ms": p.max_speed,
                "max_angular_speed_rads": p.max_angular_speed,
                "human_proximity_limit_m": p.human_proximity_limit,
                "move_timeout_s": p.move_timeout,
                "watchdog_tolerance_m": p.watchdog_tolerance,
                "min_battery_pct": p.min_battery_pct,
                "collision_zones": p.collision_zones,
            },
            "has_speed_profile": p.speed_profile is not None,
            "speed_profile_applied_to_moves": False,
            "escalation_timeout_s": p.escalation_timeout,
        }
