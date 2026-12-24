"""`apyrobo test-skill` refuses --params that is not a JSON object and a --repeat below 1."""
from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest

from apyrobo.cli import cmd_test_skill


def _args(**kwargs) -> SimpleNamespace:
    defaults = {
        "skill": "navigate_to",
        "robot": "mock://turtlebot4",
        "params": '{"x": 1.0, "y": 2.0}',
        "repeat": 1,
    }
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


@pytest.mark.parametrize(
    "params, kind",
    [
        ("[1, 2]", "an array"),
        ('"x"', "a string"),
        ("3", "a number"),
        ("2.5", "a number"),
        ("true", "true/false"),
        ("null", "null"),
    ],
)
def test_params_not_an_object_is_refused(capsys, params, kind):
    with pytest.raises(SystemExit) as exc:
        cmd_test_skill(_args(params=params))
    assert exc.value.code == 1
    out = capsys.readouterr()
    assert "--params must be a JSON object" in out.err
    assert f"got {kind}: {params}" in out.err
    assert "Traceback" not in out.err
    assert "Skill:" not in out.out  # refused before anything runs


@pytest.mark.parametrize("repeat", [0, -1, -10])
def test_repeat_below_one_is_refused(capsys, repeat):
    with pytest.raises(SystemExit) as exc:
        cmd_test_skill(_args(repeat=repeat))
    assert exc.value.code == 1
    out = capsys.readouterr()
    assert f"--repeat must be 1 or more, got {repeat}" in out.err
    assert "Passed: 0/0" not in out.out


def test_valid_object_and_repeat_still_run(capsys):
    cmd_test_skill(_args(params='{"x": 1, "y": 2}', repeat=2))
    out = capsys.readouterr().out
    assert "Passed: 2/2" in out


def test_empty_object_still_accepted(capsys):
    cmd_test_skill(_args(skill="report_status", params="{}"))
    assert "Passed: 1/1" in capsys.readouterr().out


def test_cli_array_params_exits_1_without_traceback():
    result = subprocess.run(
        [sys.executable, "-m", "apyrobo", "test-skill", "navigate_to",
         "--params", "[1, 2]"],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 1
    assert "Traceback" not in result.stderr
    assert "--params must be a JSON object" in result.stderr
