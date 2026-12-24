"""Robot.move refuses an x or y that is NaN, infinite or not a number.

The speed was checked in Robot.move but the target was not: mock:// then
reported its position as (nan, 0.0) or ('a', 1), and ros2:// built a Nav2
goal from the value. The skill handlers and the MCP server already refused
these; code that calls Robot.move directly (the README's first example)
now gets the same refusal, before any adapter is called.
"""
from __future__ import annotations

import contextlib
from unittest.mock import MagicMock

import pytest

from apyrobo.core import adapters as adapters_module
from apyrobo.core.robot import Robot

for _mod in ("isaac_adapter", "unitree_adapter", "vda5050_adapter"):
    with contextlib.suppress(ImportError):
        __import__(f"apyrobo.core.{_mod}")

NOT_FINITE = [float("nan"), float("inf"), float("-inf")]
NOT_NUMBERS = ["2.0", "kitchen", None, True, [2.0], object()]


@pytest.mark.parametrize("value", NOT_FINITE, ids=repr)
@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("uri", ["mock://bot", "gazebo://turtlebot4"])
def test_non_finite_target_refused_and_robot_does_not_move(uri, axis, value):
    robot = Robot.discover(uri)
    before = robot.get_position()
    target = {"x": 1.0, "y": 1.0, axis: value}
    with pytest.raises(ValueError, match=f"move target {axis} must be a finite number"):
        robot.move(**target)
    assert robot.get_position() == before


@pytest.mark.parametrize("value", NOT_NUMBERS, ids=repr)
@pytest.mark.parametrize("axis", ["x", "y"])
def test_non_number_target_refused(axis, value):
    robot = Robot.discover("mock://bot")
    target = {"x": 1.0, "y": 1.0, axis: value}
    with pytest.raises(ValueError, match=f"move target {axis} must be a number") as info:
        robot.move(**target)
    assert "the robot did not move" in str(info.value)
    assert robot.get_position() == (0.0, 0.0)


@pytest.mark.parametrize("scheme", sorted(adapters_module._ADAPTER_REGISTRY))
def test_every_registered_adapter_is_never_called(scheme):
    adapter = MagicMock(spec=adapters_module._ADAPTER_REGISTRY[scheme])
    robot = Robot(robot_id="r", adapter=adapter)
    with pytest.raises(ValueError):
        robot.move(float("nan"), 1.0)
    adapter.move.assert_not_called()


def test_target_is_checked_before_speed():
    robot = Robot.discover("mock://bot")
    with pytest.raises(ValueError, match="move target x"):
        robot.move(float("nan"), 0.0, speed=0)


@pytest.mark.parametrize("x, y", [(2, 3), (-1.5, 0.0), (0, 0)])
def test_ints_negatives_and_zero_still_move(x, y):
    robot = Robot.discover("mock://bot")
    robot.move(x, y)
    assert robot.get_position() == pytest.approx((x, y))


def test_numpy_floats_still_move():
    np = pytest.importorskip("numpy")
    robot = Robot.discover("mock://bot")
    robot.move(np.float32(2.0), np.float64(3.0))
    assert robot.get_position() == pytest.approx((2.0, 3.0))
