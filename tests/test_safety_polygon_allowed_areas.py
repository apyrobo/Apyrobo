"""Allowed areas can be polygons: an L-shaped flat or a rotated room."""

from __future__ import annotations

import pytest

from apyrobo.core.adapters import MockAdapter
from apyrobo.core.robot import Robot
from apyrobo.safety.enforcer import (
    SafetyEnforcer,
    SafetyPolicy,
    SafetyViolation,
    route_leaves_areas,
)

# An L: the 4 x 1 hall along y = 0..1 and the 1 x 4 wing along x = 0..1.
# Its concave corner is at (1, 1); the square (1..4, 1..4) is outside.
FLAT = {"name": "flat", "points": [[0, 0], [4, 0], [4, 1], [1, 1], [1, 4], [0, 4]]}
# A square room turned 45 degrees around (0, 0), corners 1 m from the centre.
DIAMOND = {"name": "room", "points": [[1, 0], [0, 1], [-1, 0], [0, -1]]}


def guard(*areas, start=(0.5, 0.5)):
    enforcer = SafetyEnforcer(
        Robot.discover("mock://flat_bot"),
        policy=SafetyPolicy(name="t", allowed_areas=list(areas)),
    )
    if start is not None:
        enforcer.move(*start)
    return enforcer


class Planner(MockAdapter):
    plans_own_path = True

    def __init__(self, name, route):
        super().__init__(name)
        self.route = route

    def plan_path(self, x, y):
        return self.route


def test_targets_inside_the_l_are_accepted():
    enforcer = guard(FLAT)
    enforcer.move(3.5, 0.5)  # along the hall
    enforcer.move(0.5, 0.5)
    enforcer.move(0.5, 3.5)  # up the wing
    assert enforcer.get_position() == (0.5, 3.5)


def test_target_in_the_missing_corner_is_refused():
    enforcer = guard(FLAT)
    with pytest.raises(SafetyViolation, match="outside every allowed area"):
        enforcer.move(3.0, 3.0)  # inside the L's bounding box, not in the L
    assert enforcer.get_position() == (0.5, 0.5)
    assert enforcer.violations[-1]["type"] == "outside_allowed_area"


def test_straight_line_across_the_concave_corner_is_refused():
    enforcer = guard(FLAT, start=(3.5, 0.5))
    with pytest.raises(SafetyViolation, match="leaves the allowed areas at"):
        enforcer.move(0.5, 3.5)  # both ends inside; the line cuts the corner
    assert enforcer.get_position() == (3.5, 0.5)
    violation = enforcer.violations[-1]
    assert violation["type"] == "allowed_area_path"
    assert violation["left_at"] == pytest.approx((3.0, 1.0))


def test_planned_route_around_the_corner_is_accepted_and_one_cutting_it_refused():
    around = Planner("p", [(3.5, 0.5), (0.5, 0.5), (0.5, 3.5)])
    enforcer = SafetyEnforcer(
        Robot(robot_id="p", adapter=around),
        policy=SafetyPolicy(name="p", allowed_areas=[FLAT]),
    )
    assert enforcer.route_fault(0.5, 3.5) is None
    around.route = [(3.5, 0.5), (2.0, 2.0), (0.5, 3.5)]
    fault = enforcer.route_fault(0.5, 3.5)
    assert fault is not None
    assert fault["left_at"] == pytest.approx((3.0, 1.0))


def test_rotated_room():
    enforcer = guard(DIAMOND, start=(0.0, 0.0))
    enforcer.move(0.4, 0.4)
    with pytest.raises(SafetyViolation, match="outside every allowed area"):
        enforcer.move(0.6, 0.6)  # inside the bounding box, outside the room
    assert enforcer.get_position() == (0.4, 0.4)


@pytest.mark.parametrize(
    "route, left_at",
    [
        ([(0.5, 0.5), (3.5, 0.5)], None),
        ([(0.5, 0.5), (0.5, 3.5)], None),
        ([(3.5, 0.5), (0.5, 3.5)], (3.0, 1.0)),
        # Along an edge, and through the concave corner itself, stays inside.
        ([(0, 0), (4, 0)], None),
        ([(1, 4), (1, 1), (4, 1)], None),
        # Starting outside, drive in: the way in is not checked.
        ([(3, 3), (3, 0.5)], None),
        # In, then out through the far end of the hall.
        ([(0.5, 0.5), (5, 0.5)], (4.0, 0.5)),
    ],
)
def test_route_leaves_polygon(route, left_at):
    result = route_leaves_areas(route, [FLAT])
    if left_at is None:
        assert result is None
    else:
        assert result == pytest.approx(left_at)


def test_polygon_and_rectangle_touching_count_as_one_space():
    annex = {"x_min": 4, "y_min": 0, "x_max": 6, "y_max": 1}
    assert route_leaves_areas([(0.5, 0.5), (5.5, 0.5)], [FLAT, annex]) is None
    assert route_leaves_areas([(0.5, 0.5), (5.5, 0.5)], [annex, FLAT]) is None
    enforcer = guard(FLAT, annex)
    enforcer.move(5.5, 0.5)
    assert enforcer.get_position() == (5.5, 0.5)


def test_self_crossing_allowed_area_is_refused():
    with pytest.raises(ValueError, match="allowed area"):
        SafetyPolicy(name="t", allowed_areas=[{"points": [[0, 0], [2, 2], [2, 0], [0, 2]]}])
