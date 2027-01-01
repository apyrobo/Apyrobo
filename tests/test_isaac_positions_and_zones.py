"""The no-go zone check works on both Isaac adapters.

It reads where a drive starts from get_position(). isaac:// always answered
(0, 0), and isaac_sim:// added a heading that the check could not unpack.
"""

from __future__ import annotations

import pytest

import apyrobo.core.isaac_adapter  # noqa: F401  # registers isaac_sim://
from apyrobo.core.adapters import _ADAPTER_REGISTRY
from apyrobo.core.robot import Robot
from apyrobo.safety.enforcer import SafetyEnforcer, SafetyPolicy, SafetyViolation

WALL = {"x_min": 2.0, "x_max": 3.0, "y_min": -1.0, "y_max": 10.0}
URIS = ["isaac://zones", "isaac_sim://zones"]


@pytest.fixture(params=URIS)
def robot(request):
    # isaac_sim:// sends nothing only when asked to (offline=True).
    kwargs = {"offline": True} if request.param.startswith("isaac_sim://") else {}
    robot = Robot.discover(request.param, **kwargs)
    robot.move(5.0, 5.0)  # past the wall, before any policy applies
    return robot


def test_position_is_where_the_robot_went(robot):
    assert robot.get_position() == (5.0, 5.0)


def test_a_drive_through_a_zone_is_refused(robot):
    enforcer = SafetyEnforcer(robot, policy=SafetyPolicy(collision_zones=[WALL]))
    with pytest.raises(SafetyViolation) as refused:
        enforcer.move(0.0, 5.0)
    assert "position unavailable" not in str(refused.value)
    assert robot.get_position() == (5.0, 5.0)


def test_a_drive_that_stays_clear_is_allowed(robot):
    enforcer = SafetyEnforcer(robot, policy=SafetyPolicy(collision_zones=[WALL]))
    enforcer.move(6.0, 5.0)
    assert robot.get_position() == (6.0, 5.0)


def test_isaac_sim_rest_pose_gives_position_and_heading(monkeypatch):
    pose = {"x": 1.5, "y": -2.0, "theta": 0.7}
    # Other tests reload the module, so patch the one the registered class uses.
    module = _ADAPTER_REGISTRY["isaac_sim"].connect.__globals__
    monkeypatch.setitem(module, "_isaac_rest_request", lambda *a, **k: pose)
    robot = Robot.discover("isaac_sim://rest")
    robot.connect()
    assert robot.get_position() == (1.5, -2.0)
    assert robot.get_orientation() == pytest.approx(0.7)
