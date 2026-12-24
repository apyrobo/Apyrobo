"""`apyrobo policy add` refuses a blank description.

Before this fix, `apyrobo policy add ""` (or only spaces) stored a policy with
no rule: it listed as `custom(raw=) [hard] —  [not checked]` and every
`apyrobo policy check` reported it as not checked.
"""
from __future__ import annotations

import argparse
import subprocess
import sys

import pytest

from apyrobo.cli import cmd_policy


def _args(sub: str, db: str, **kw) -> argparse.Namespace:
    base = {"policy_command": sub, "db": db, "json": False, "description": "",
            "severity": "hard", "policy_id": "", "action": "", "all": False}
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.mark.parametrize("description", ["", " ", "   \t  ", "\n"])
def test_blank_description_is_refused_and_nothing_stored(tmp_path, capsys, description) -> None:
    db = str(tmp_path / "p.db")
    with pytest.raises(SystemExit) as exc:
        cmd_policy(_args("add", db, description=description))
    assert exc.value.code == 2
    out = capsys.readouterr()
    assert out.out == ""
    assert "policy description is empty" in out.err
    assert len(out.err.strip().splitlines()) == 1

    cmd_policy(_args("list", db, all=True))
    assert capsys.readouterr().out.strip() == "No safety policies defined."


def test_blank_description_with_json_is_refused(tmp_path, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        cmd_policy(_args("add", str(tmp_path / "p.db"), description="  ", json=True))
    assert exc.value.code == 2
    assert capsys.readouterr().out == ""


def test_non_blank_rule_still_stored(tmp_path, capsys) -> None:
    db = str(tmp_path / "p.db")
    cmd_policy(_args("add", db, description="never exceed 0.5 m/s"))
    assert "Added policy" in capsys.readouterr().out
    cmd_policy(_args("list", db))
    assert "speed_limit" in capsys.readouterr().out


def test_cli_exit_code_for_blank_description(tmp_path) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "apyrobo.cli", "policy", "add", "",
         "--db", str(tmp_path / "p.db")],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 2, proc.stderr
    assert "policy description is empty" in proc.stderr
