"""
Extended built-in skill handlers — additional handlers beyond the core 6.

Auto-registered via @skill_handler when imported.
"""

from __future__ import annotations

import logging
import math
from typing import Any

from apyrobo.skills.handlers import skill_handler

logger = logging.getLogger(__name__)


def _route_waypoints(skill: str, params: dict[str, Any]) -> list[tuple[float, float]]:
    """Return the waypoints as (x, y) floats, or raise ValueError saying why.

    Every waypoint is checked before the robot is asked to move, so a bad
    third waypoint does not leave the robot stopped after the second. A
    missing x or y is refused instead of becoming 0.0, and an empty list is
    refused instead of reporting success without moving.
    """
    waypoints = params.get("waypoints")
    if not isinstance(waypoints, (list, tuple)) or not waypoints:
        raise ValueError(
            f"{skill} needs at least one waypoint, like "
            '{"waypoints": [{"x": 1, "y": 2}]}, got '
            f"{waypoints!r} (the robot did not move)"
        )
    route: list[tuple[float, float]] = []
    for index, wp in enumerate(waypoints, start=1):
        if not isinstance(wp, dict):
            raise ValueError(
                f"{skill} waypoint {index} must be an object with x and y, "
                f"got {wp!r} (the robot did not move)"
            )
        coords = []
        for key in ("x", "y"):
            value = wp.get(key)
            if value is None:
                raise ValueError(
                    f"{skill} waypoint {index} has no {key!r}; give both x "
                    "and y (the robot did not move)"
                )
            number = None
            if not isinstance(value, bool):
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    number = None
            if number is None or not math.isfinite(number):
                raise ValueError(
                    f"{skill} waypoint {index} {key!r} must be a finite "
                    f"number, got {value!r} (the robot did not move)"
                )
            coords.append(number)
        route.append((coords[0], coords[1]))
    return route


def _route_loops(skill: str, params: dict[str, Any], key: str = "loops") -> int:
    """Return params[key] (default 1) as a whole number of at least 1."""
    loops = params.get(key, 1)
    if isinstance(loops, bool) or not isinstance(loops, (int, float, str)):
        loops_ok = False
    else:
        try:
            number = float(loops)
        except ValueError:
            number = float("nan")
        loops_ok = math.isfinite(number) and number >= 1 and number == int(number)
    if not loops_ok:
        raise ValueError(
            f"{skill} {key!r} must be a whole number of at least 1, got "
            f"{loops!r} (the robot did not move)"
        )
    return int(float(loops))


def _finite_param(skill: str, params: dict[str, Any], key: str, default: float) -> float:
    """Return params[key] as a finite float; missing or None means *default*.

    A bool, a non-number or a NaN/infinite value raises ValueError naming the
    parameter instead of becoming 1.0 (True) or an error from float().
    """
    value = params.get(key)
    if value is None:
        return default
    number = None
    if not isinstance(value, bool):
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = None
    if number is None or not math.isfinite(number):
        raise ValueError(
            f"{skill} {key!r} must be a finite number, got {value!r} "
            "(the robot did not move)"
        )
    return number


@skill_handler("report_battery_status")
def _report_battery_status(robot: Any, params: dict[str, Any]) -> bool:
    health = robot.get_health()
    battery = health.get("battery_pct", "unknown")
    logger.info("Battery status: %s%%", battery)
    return True


@skill_handler("waypoint_tour")
def _waypoint_tour(robot: Any, params: dict[str, Any]) -> bool:
    route = _route_waypoints("waypoint_tour", params)
    loops = _route_loops("waypoint_tour", params)
    speed = params.get("speed", 0.5)
    for _ in range(loops):
        for x, y in route:
            robot.move(x=x, y=y, speed=speed)
    return True


@skill_handler("dock_to_charger")
def _dock_to_charger(robot: Any, params: dict[str, Any]) -> bool:
    dock_x = _finite_param("dock_to_charger", params, "dock_x", 0.0)
    dock_y = _finite_param("dock_to_charger", params, "dock_y", 0.0)
    robot.move(x=dock_x, y=dock_y, speed=0.3)
    robot.connect()
    return True


@skill_handler("patrol_route")
def _patrol_route(robot: Any, params: dict[str, Any]) -> bool:
    route = _route_waypoints("patrol_route", params)
    loops = _route_loops("patrol_route", params)
    speed = params.get("speed", 0.5)
    for _ in range(loops):
        for x, y in route:
            robot.move(x=x, y=y, speed=speed)
            # Scan at each waypoint
            robot.rotate(angle_rad=6.283, speed=0.3)
            caps = robot.capabilities()
            logger.info(
                "Patrol checkpoint (%.1f, %.1f): %d sensors active",
                x, y, len(caps.sensors),
            )
    return True


@skill_handler("scan_area")
def _scan_area(robot: Any, params: dict[str, Any]) -> bool:
    rotation_speed = _finite_param("scan_area", params, "rotation_speed", 0.3)
    # 0 or a negative count used to report a finished scan without turning,
    # and 2.7 silently became 2.
    full_rotations = _route_loops("scan_area", params, key="full_rotations")
    for _ in range(full_rotations):
        robot.rotate(angle_rad=6.283, speed=rotation_speed)
    caps = robot.capabilities()
    logger.info("Scan complete: %d sensors reported", len(caps.sensors))
    return True
