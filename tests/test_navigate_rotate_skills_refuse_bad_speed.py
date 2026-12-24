"""navigate_to and rotate refuse a speed that is not a finite number.

``speed: true`` used to drive at 1.0 (float(True)), and ``speed: "fast"``
raised a bare float() error. Both skills now raise a ValueError naming the
skill and 'speed' before the robot moves. A missing or null speed still means
the adapter's default, and numbers (including numeric strings) are unchanged.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

import apyrobo.skills.builtins  # noqa: F401  (registers the handlers)
from apyrobo.core.robot import Robot
from apyrobo.skills.handlers import dispatch

BAD_SPEEDS = [True, False, "fast", [0.5], {"v": 1}, float("nan"), float("inf"), "-inf"]


@pytest.mark.parametrize("speed", BAD_SPEEDS)
def test_navigate_to_refuses_bad_speed(speed) -> None:
    robot = Robot.discover("mock://bad_speed")
    before = robot.get_position()
    with pytest.raises(ValueError, match="navigate_to 'speed' must be a finite number"):
        dispatch("navigate_to", robot, {"x": 1.0, "y": 2.0, "speed": speed})
    assert robot.get_position() == before


@pytest.mark.parametrize("speed", BAD_SPEEDS)
def test_rotate_refuses_bad_speed(speed) -> None:
    robot = Robot.discover("mock://bad_speed")
    before = robot.get_orientation()
    with pytest.raises(ValueError, match="rotate 'speed' must be a finite number"):
        dispatch("rotate", robot, {"angle_rad": 1.0, "speed": speed})
    assert robot.get_orientation() == before


@pytest.mark.parametrize("params", [
    {"x": 1.0, "y": 2.0},
    {"x": 1.0, "y": 2.0, "speed": None},
    {"x": 1.0, "y": 2.0, "speed": 0.5},
    {"x": 1.0, "y": 2.0, "speed": 1},
    {"x": 1.0, "y": 2.0, "speed": "0.5"},
])
def test_navigate_to_valid_speed_still_moves(params: dict) -> None:
    robot = Robot.discover("mock://bad_speed")
    assert dispatch("navigate_to", robot, params) is True
    assert robot.get_position() == pytest.approx((1.0, 2.0))


@pytest.mark.parametrize("speed", [None, 0.5, -0.5, "1"])
def test_rotate_valid_speed_still_turns(speed) -> None:
    robot = Robot.discover("mock://bad_speed")
    params = {"angle_rad": 1.0}
    if speed is not None:
        params["speed"] = speed
    assert dispatch("rotate", robot, params) is True
    assert robot.get_orientation() != 0.0


def test_missing_target_is_still_named_before_speed() -> None:
    robot = Robot.discover("mock://bad_speed")
    with pytest.raises(ValueError, match="'y' is missing"):
        dispatch("navigate_to", robot, {"x": 1.0, "speed": True})


def test_test_skill_cli_refuses_bool_speed(tmp_path) -> None:
    env = {"HOME": str(tmp_path), "PATH": "", "PYTHONPATH": ":".join(sys.path)}
    proc = subprocess.run(
        [sys.executable, "-m", "apyrobo.cli", "test-skill", "navigate_to",
         "--params", json.dumps({"x": 1, "y": 2, "speed": True})],
        capture_output=True, text=True, timeout=120, env=env,
    )
    out = proc.stdout + proc.stderr
    assert proc.returncode == 1, out
    assert "navigate_to 'speed' must be a finite number, got True" in out
