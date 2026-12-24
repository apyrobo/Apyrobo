"""Robot.rotate refuses an angle or speed that is NaN, infinite or not a number.

Robot.rotate passed both straight to the adapter: mock:// then reported its
heading as nan. The skill handlers, the safety enforcer and the MCP server
already refused these; code that calls Robot.rotate directly now gets the
same refusal, before any adapter is called.
"""
from __future__ import annotations

import contextlib
import math
from unittest.mock import MagicMock

import pytest

from apyrobo.core import adapters as adapters_module
from apyrobo.core.robot import Robot

for _mod in ("isaac_adapter", "unitree_adapter", "vda5050_adapter"):
    with contextlib.suppress(ImportError):
        __import__(f"apyrobo.core.{_mod}")

NOT_FINITE = [float("nan"), float("inf"), float("-inf")]
NOT_NUMBERS = ["1.57", "left", None, True, [1.0], object()]


def _heading(robot: Robot) -> float:
    return robot._adapter._orientation


@pytest.mark.parametrize("value", NOT_FINITE, ids=repr)
def test_non_finite_angle_refused_and_heading_unchanged(value):
    robot = Robot.discover("mock://bot")
    with pytest.raises(ValueError, match="rotate angle_rad must be a finite number") as info:
        robot.rotate(value)
    assert "the robot did not turn" in str(info.value)
    assert _heading(robot) == 0.0
    assert robot._adapter.rotate_history == []


@pytest.mark.parametrize("value", NOT_NUMBERS, ids=repr)
def test_non_number_angle_refused(value):
    robot = Robot.discover("mock://bot")
    with pytest.raises(ValueError, match="rotate angle_rad must be a number"):
        robot.rotate(value)
    assert robot._adapter.rotate_history == []


@pytest.mark.parametrize("value", NOT_FINITE + ["0.5", True], ids=repr)
def test_bad_speed_refused(value):
    robot = Robot.discover("mock://bot")
    with pytest.raises(ValueError, match="rotate speed must be a"):
        robot.rotate(1.0, speed=value)
    assert robot._adapter.rotate_history == []


@pytest.mark.parametrize("scheme", sorted(adapters_module._ADAPTER_REGISTRY))
def test_every_registered_adapter_is_never_called(scheme):
    adapter = MagicMock(spec=adapters_module._ADAPTER_REGISTRY[scheme])
    robot = Robot(robot_id="r", adapter=adapter)
    with pytest.raises(ValueError):
        robot.rotate(float("nan"))
    adapter.rotate.assert_not_called()


@pytest.mark.parametrize(
    ("angle", "speed"),
    [(1.0, None), (0, None), (-math.pi, 0.5), (2, -0.3)],
)
def test_good_values_still_turn(angle, speed):
    robot = Robot.discover("mock://bot")
    robot.rotate(angle, speed=speed)
    assert robot._adapter.rotate_history == [{"angle_rad": angle, "speed": speed}]


def test_numpy_float_still_turns():
    np = pytest.importorskip("numpy")
    robot = Robot.discover("mock://bot")
    robot.rotate(np.float64(0.5), speed=np.float32(0.2))
    assert len(robot._adapter.rotate_history) == 1
