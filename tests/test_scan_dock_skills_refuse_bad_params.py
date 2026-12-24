"""scan_area and dock_to_charger refuse parameters they cannot act on as given.

scan_area with full_rotations 0 or below reported a finished scan without
turning, and 2.7 silently became 2. dock_to_charger turned dock_x=true into
1.0 and dock_x=null into a bare float() TypeError. Both now raise a
ValueError naming the parameter before the robot is asked to move.
"""

from __future__ import annotations

import json
import subprocess
import sys
from unittest.mock import MagicMock

import pytest

import apyrobo.skills.builtins_extended  # noqa: F401  (registers the handlers)
from apyrobo.skills.handlers import dispatch


@pytest.fixture
def robot() -> MagicMock:
    r = MagicMock()
    r.capabilities.return_value = MagicMock(sensors=[])
    return r


@pytest.mark.parametrize("bad", [0, -2, 2.7, "x", True, None, float("nan"), [1]])
def test_scan_area_refuses_bad_full_rotations(bad, robot: MagicMock) -> None:
    with pytest.raises(ValueError, match="scan_area 'full_rotations' must be a whole number"):
        dispatch("scan_area", robot, {"full_rotations": bad})
    robot.rotate.assert_not_called()


@pytest.mark.parametrize("bad", ["fast", True, float("nan"), float("inf"), [0.3]])
def test_scan_area_refuses_bad_rotation_speed(bad, robot: MagicMock) -> None:
    with pytest.raises(ValueError, match="scan_area 'rotation_speed' must be a finite number"):
        dispatch("scan_area", robot, {"rotation_speed": bad})
    robot.rotate.assert_not_called()


@pytest.mark.parametrize("count, turns", [(1, 1), (2, 2), (3.0, 3), ("2", 2)])
def test_scan_area_turns_full_rotations_times(count, turns, robot: MagicMock) -> None:
    assert dispatch("scan_area", robot, {"full_rotations": count}) is True
    assert robot.rotate.call_count == turns
    robot.rotate.assert_called_with(angle_rad=6.283, speed=0.3)


def test_scan_area_defaults_unchanged(robot: MagicMock) -> None:
    assert dispatch("scan_area", robot, {}) is True
    robot.rotate.assert_called_once_with(angle_rad=6.283, speed=0.3)


@pytest.mark.parametrize("key", ["dock_x", "dock_y"])
@pytest.mark.parametrize("bad", [True, "dock", float("nan"), float("-inf"), {"x": 1}])
def test_dock_to_charger_refuses_bad_coordinate(key, bad, robot: MagicMock) -> None:
    with pytest.raises(ValueError, match=f"dock_to_charger '{key}' must be a finite number"):
        dispatch("dock_to_charger", robot, {key: bad})
    robot.move.assert_not_called()
    robot.connect.assert_not_called()


def test_dock_to_charger_null_means_the_default(robot: MagicMock) -> None:
    assert dispatch("dock_to_charger", robot, {"dock_x": None, "dock_y": None}) is True
    robot.move.assert_called_once_with(x=0.0, y=0.0, speed=0.3)


def test_dock_to_charger_drives_to_the_given_dock(robot: MagicMock) -> None:
    assert dispatch("dock_to_charger", robot, {"dock_x": 10, "dock_y": "-2.5"}) is True
    robot.move.assert_called_once_with(x=10.0, y=-2.5, speed=0.3)
    robot.connect.assert_called_once_with()


def test_test_skill_cli_says_why(tmp_path) -> None:
    """apyrobo test-skill scan_area with full_rotations 0 names the parameter."""
    env = {"HOME": str(tmp_path), "PATH": "", "PYTHONPATH": ":".join(sys.path)}
    proc = subprocess.run(
        [sys.executable, "-m", "apyrobo.cli", "test-skill", "scan_area",
         "--params", json.dumps({"full_rotations": 0})],
        capture_output=True, text=True, timeout=120, env=env,
    )
    assert proc.returncode == 1
    assert "scan_area 'full_rotations' must be a whole number" in proc.stdout + proc.stderr

    ok = subprocess.run(
        [sys.executable, "-m", "apyrobo.cli", "test-skill", "scan_area"],
        capture_output=True, text=True, timeout=120, env=env,
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr
