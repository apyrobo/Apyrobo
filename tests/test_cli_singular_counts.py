"""CLI summaries say "1 skill" and "1 warning", not "1 skills" and "1 warnings".

`apyrobo plan "go to (1, 2)"`, the first command most people try, printed
"Plan: 1 skills"; `apyrobo doctor` printed "1 warnings", `apyrobo connect
--verify` "1 failures" and `apyrobo pkg list` "(1 skills)". Other counts read
as before ("4 skills", "0 failures").
"""

from __future__ import annotations

import argparse
import json
import sys
from unittest.mock import MagicMock

import pytest

import apyrobo.cli as _cli
from apyrobo.cli import _CheckResult, _count, cmd_connect, cmd_doctor


@pytest.mark.parametrize(
    "n, word, expected",
    [
        (0, "skill", "0 skills"),
        (1, "skill", "1 skill"),
        (2, "skill", "2 skills"),
        (1, "warning", "1 warning"),
        (3, "failure", "3 failures"),
    ],
)
def test_count(n, word, expected):
    assert _count(n, word) == expected


def _main(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["apyrobo", *argv])
    _cli.main()


def test_plan_with_one_step_says_one_skill(monkeypatch, capsys):
    _main(monkeypatch, "plan", "go to (1, 2)", "--robot", "mock://turtlebot4",
          "--provider", "rule")
    lines = capsys.readouterr().out.splitlines()
    assert "Plan: 1 skill" in lines


def test_plan_with_several_steps_still_says_skills(monkeypatch, capsys):
    _main(monkeypatch, "plan", "deliver from (1, 1) to (5, 1)", "--robot",
          "mock://turtlebot4", "--provider", "rule")
    assert "Plan: 4 skills" in capsys.readouterr().out.splitlines()


def test_doctor_summary_one_warning_one_failure(monkeypatch, capsys):
    monkeypatch.setattr(
        _cli, "run_doctor_checks",
        lambda: [
            _CheckResult("pass", "ok"),
            _CheckResult("warn", "iffy"),
            _CheckResult("fail", "broken"),
        ],
    )
    with pytest.raises(SystemExit):
        cmd_doctor(argparse.Namespace())
    out = capsys.readouterr().out
    assert "1 passed · 1 warning · 1 failure" in out.splitlines()


def test_doctor_summary_plural_counts_unchanged(monkeypatch, capsys):
    monkeypatch.setattr(
        _cli, "run_doctor_checks",
        lambda: [_CheckResult("pass", "a"), _CheckResult("warn", "b"),
                 _CheckResult("warn", "c")],
    )
    cmd_doctor(argparse.Namespace())
    assert "1 passed · 2 warnings · 0 failures" in capsys.readouterr().out.splitlines()


def _robot(cap_names: tuple[str, ...]) -> MagicMock:
    robot = MagicMock()
    robot.get_position.return_value = (0.0, 0.0)
    robot.get_health.return_value = {"battery_pct": 100.0}
    caps = MagicMock()
    caps.capabilities = [MagicMock() for _ in cap_names]
    for cap, name in zip(caps.capabilities, cap_names, strict=True):
        cap.name = name
    robot.capabilities.return_value = caps
    return robot


def _connect(monkeypatch, robot) -> None:
    monkeypatch.setattr(_cli, "_connect_with_timeout",
                        lambda uri, timeout: (robot, 0.1, None))
    cmd_connect(argparse.Namespace(uri="mock://x", verify=True, timeout=1.0,
                                   json=False))


def test_connect_verify_one_capability(monkeypatch, capsys):
    _connect(monkeypatch, _robot(("navigate_to",)))
    assert "(1 skill)" in capsys.readouterr().out


def test_connect_verify_one_failure(monkeypatch, capsys):
    robot = _robot(("navigate_to",))
    robot.capabilities.side_effect = RuntimeError("broken")
    with pytest.raises(SystemExit):
        _connect(monkeypatch, robot)
    last = capsys.readouterr().out.rstrip().splitlines()[-1]
    assert last.endswith("· 0 warnings · 1 failure")


def test_pkg_list_one_skill(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    registry = str(tmp_path / "registry")
    _main(monkeypatch, "pkg", "init", "demo")
    _main(monkeypatch, "skills", "--export", "navigate_to")
    exported = capsys.readouterr().out
    exported = exported[exported.index("{"):]
    (tmp_path / "demo" / "skills" / "navigate_to.json").write_text(exported)
    manifest = tmp_path / "demo" / "skill-package.json"
    data = json.loads(manifest.read_text())
    data["skills"] = ["navigate_to"]
    manifest.write_text(json.dumps(data))
    _main(monkeypatch, "pkg", "pack", "./demo")
    _main(monkeypatch, "pkg", "--registry-dir", registry, "install", "demo-0.1.0.skillpkg")
    capsys.readouterr()
    _main(monkeypatch, "pkg", "--registry-dir", registry, "list")
    assert "  demo@0.1.0  (1 skill)" in capsys.readouterr().out.splitlines()
