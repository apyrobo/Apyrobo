"""A person or obstacle whose position is not a number refuses the move.

A NaN position made every distance comparison False, so a detected person
next to the target never blocked it, and a NaN or negative obstacle radius
made a dynamic zone that blocked nothing. The enforcer cannot tell where
such a thing is, so it refuses rather than passes.
"""

from __future__ import annotations

import math

import pytest

from apyrobo.core.robot import Robot
from apyrobo.safety.enforcer import SafetyEnforcer, SafetyPolicy, SafetyViolation
from apyrobo.sensors.pipeline import DetectedObject, Obstacle, WorldState

NAN = float("nan")
INF = float("inf")


def _enforcer(ws: WorldState) -> tuple[SafetyEnforcer, Robot]:
    robot = Robot.discover("mock://unreadable_world")
    policy = SafetyPolicy(name="unreadable_world", human_proximity_limit=1.0)
    return SafetyEnforcer(robot, policy=policy, world_state=ws), robot


def _world(obstacles: list[Obstacle] | None = None,
           people: list[DetectedObject] | None = None) -> WorldState:
    ws = WorldState()
    ws.obstacles = list(obstacles or [])
    ws.detected_objects = list(people or [])
    return ws


def _types(enforcer: SafetyEnforcer) -> list[str]:
    return [v["type"] for v in enforcer.violations]


# --- people --------------------------------------------------------------

@pytest.mark.parametrize(("x", "y"), [(NAN, 2.0), (2.0, NAN), (INF, 2.0), (2.0, -INF)])
def test_a_person_with_no_readable_position_refuses_the_move(x: float, y: float) -> None:
    enforcer, robot = _enforcer(_world(people=[DetectedObject("p1", "person", x, y)]))
    with pytest.raises(SafetyViolation, match="person p1 .* not a number"):
        enforcer.move(2.0, 2.0)
    assert robot.get_position() == (0.0, 0.0)
    assert _types(enforcer) == ["human_position_unreadable"]
    record = enforcer.violations[0]
    assert record["human_id"] == "p1"
    assert record["target_position"] == (2.0, 2.0)


def test_an_unreadable_object_that_is_not_a_person_changes_nothing() -> None:
    enforcer, robot = _enforcer(_world(people=[DetectedObject("c1", "chair", NAN, NAN)]))
    enforcer.move(2.0, 2.0)
    assert robot.get_position() == (2.0, 2.0)
    assert _types(enforcer) == []


def test_a_readable_person_far_away_still_lets_the_move_through() -> None:
    enforcer, robot = _enforcer(_world(people=[DetectedObject("p1", "person", 9.0, 9.0)]))
    enforcer.move(2.0, 2.0)
    assert robot.get_position() == (2.0, 2.0)


def test_a_readable_person_next_to_the_target_still_blocks_it() -> None:
    enforcer, _ = _enforcer(_world(people=[DetectedObject("p1", "person", 2.2, 2.0)]))
    with pytest.raises(SafetyViolation, match="Human detected"):
        enforcer.move(2.0, 2.0)
    assert _types(enforcer) == ["human_proximity"]


# --- obstacles -----------------------------------------------------------

@pytest.mark.parametrize(("x", "y", "radius"), [
    pytest.param(2.0, 2.0, NAN, id="nan radius"),
    pytest.param(2.0, 2.0, -1.0, id="negative radius"),
    pytest.param(2.0, 2.0, INF, id="inf radius"),
    pytest.param(NAN, 2.0, 1.0, id="nan x"),
    pytest.param(2.0, INF, 1.0, id="inf y"),
])
def test_an_unreadable_obstacle_refuses_the_move(x: float, y: float, radius: float) -> None:
    enforcer, robot = _enforcer(_world(obstacles=[Obstacle(x, y, radius, source="lidar")]))
    with pytest.raises(SafetyViolation, match="obstacle from lidar .* cannot be checked"):
        enforcer.move(2.0, 2.0)
    assert robot.get_position() == (0.0, 0.0)
    assert _types(enforcer) == ["dynamic_obstacle_unreadable"]
    obstacle = enforcer.violations[0]["obstacle"]
    assert obstacle["source"] == "lidar"
    assert math.isnan(obstacle["radius"]) if math.isnan(radius) else obstacle["radius"] == radius


def test_move_violation_reports_an_unreadable_obstacle_without_recording_it() -> None:
    enforcer, _ = _enforcer(_world(obstacles=[Obstacle(2.0, 2.0, NAN, source="lidar")]))
    violation = enforcer.move_violation(5.0, 5.0)
    assert violation is not None
    assert violation["type"] == "dynamic_obstacle_unreadable"
    assert "cannot be checked" in violation["message"]
    assert enforcer.move_problem(5.0, 5.0) == violation["message"]
    assert enforcer.violations == []


def test_route_fault_raises_for_an_unreadable_obstacle() -> None:
    enforcer, _ = _enforcer(_world(obstacles=[Obstacle(2.0, 2.0, -0.5, source="lidar")]))
    with pytest.raises(SafetyViolation, match="cannot be checked"):
        enforcer.route_fault(5.0, 5.0)
    assert _types(enforcer) == ["dynamic_obstacle_unreadable"]


def test_a_zero_radius_obstacle_is_still_a_point_zone() -> None:
    enforcer, _ = _enforcer(_world(obstacles=[Obstacle(2.0, 2.0, 0.0)]))
    with pytest.raises(SafetyViolation, match="dynamic obstacle zone"):
        enforcer.move(2.0, 2.0)


def test_a_readable_obstacle_away_from_the_route_lets_the_move_through() -> None:
    enforcer, robot = _enforcer(_world(obstacles=[Obstacle(9.0, -9.0, 0.5)]))
    enforcer.move(2.0, 2.0)
    assert robot.get_position() == (2.0, 2.0)
