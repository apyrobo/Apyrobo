"""waypoint_tour and patrol_route refuse a route they cannot drive as given.

A waypoint with no x or y used to become 0.0, so {"x": 3} drove the robot to
(3, 0); an empty or missing waypoint list reported success without moving.
Both are now refused with a ValueError before the robot is asked to move.
"""

from __future__ import annotations

import json
import subprocess
import sys
from unittest.mock import MagicMock

import pytest

import apyrobo.skills.builtins_extended  # noqa: F401  (registers the handlers)
from apyrobo.skills.handlers import dispatch

SKILLS = ("waypoint_tour", "patrol_route")


@pytest.fixture
def robot() -> MagicMock:
    r = MagicMock()
    r.capabilities.return_value = MagicMock(sensors=[])
    return r


@pytest.mark.parametrize("skill", SKILLS)
@pytest.mark.parametrize("params", [{}, {"waypoints": []}, {"waypoints": None},
                                    {"waypoints": "1,2"}])
def test_no_waypoints_is_refused(skill: str, params: dict, robot: MagicMock) -> None:
    with pytest.raises(ValueError, match="needs at least one waypoint"):
        dispatch(skill, robot, params)
    robot.move.assert_not_called()


@pytest.mark.parametrize("skill", SKILLS)
@pytest.mark.parametrize("missing", ["x", "y"])
def test_missing_coordinate_is_refused_not_zero(
    skill: str, missing: str, robot: MagicMock
) -> None:
    wp = {"x": 3.0, "y": 4.0}
    del wp[missing]
    with pytest.raises(ValueError, match=f"waypoint 2 has no '{missing}'"):
        dispatch(skill, robot, {"waypoints": [{"x": 1, "y": 1}, wp]})
    # Checked before any move: the first, valid waypoint was not driven either.
    robot.move.assert_not_called()


@pytest.mark.parametrize("skill", SKILLS)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "a", True, [1]])
def test_bad_coordinate_is_refused(skill: str, bad: object, robot: MagicMock) -> None:
    with pytest.raises(ValueError, match="waypoint 1 'x' must be a finite number"):
        dispatch(skill, robot, {"waypoints": [{"x": bad, "y": 0}]})
    robot.move.assert_not_called()


@pytest.mark.parametrize("skill", SKILLS)
def test_waypoint_not_an_object_is_refused(skill: str, robot: MagicMock) -> None:
    with pytest.raises(ValueError, match="waypoint 1 must be an object with x and y"):
        dispatch(skill, robot, {"waypoints": [[1, 2]]})
    robot.move.assert_not_called()


@pytest.mark.parametrize("skill", SKILLS)
@pytest.mark.parametrize("loops", [0, -1, 1.5, "two", None, True])
def test_bad_loops_is_refused(skill: str, loops: object, robot: MagicMock) -> None:
    with pytest.raises(ValueError, match="'loops' must be a whole number of at least 1"):
        dispatch(skill, robot, {"waypoints": [{"x": 1, "y": 2}], "loops": loops})
    robot.move.assert_not_called()


@pytest.mark.parametrize("skill", SKILLS)
def test_valid_route_still_drives(skill: str, robot: MagicMock) -> None:
    result = dispatch(skill, robot, {
        "waypoints": [{"x": 1, "y": 0}, {"x": "2.5", "y": 3}],
        "speed": 0.4,
        "loops": 2,
    })
    assert result is True
    moves = [c.kwargs for c in robot.move.call_args_list]
    assert moves == [
        {"x": 1.0, "y": 0.0, "speed": 0.4},
        {"x": 2.5, "y": 3.0, "speed": 0.4},
    ] * 2


def test_test_skill_cli_says_why(tmp_path) -> None:
    """apyrobo test-skill patrol_route with no --params names the missing route."""
    proc = subprocess.run(
        [sys.executable, "-m", "apyrobo.cli", "test-skill", "patrol_route"],
        capture_output=True, text=True, timeout=120,
        env={"HOME": str(tmp_path), "PATH": "", "PYTHONPATH": ":".join(sys.path)},
    )
    assert proc.returncode == 1
    assert "patrol_route needs at least one waypoint" in proc.stdout + proc.stderr

    ok = subprocess.run(
        [sys.executable, "-m", "apyrobo.cli", "test-skill", "patrol_route",
         "--params", json.dumps({"waypoints": [{"x": 1, "y": 2}]})],
        capture_output=True, text=True, timeout=120,
        env={"HOME": str(tmp_path), "PATH": "", "PYTHONPATH": ":".join(sys.path)},
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "Passed: 1/1" in ok.stdout
