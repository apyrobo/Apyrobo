"""`apyrobo policy add` must say the stored rule is not applied to motion.

`apyrobo execute` and `apyrobo mcp` do not read the policy store
(docs/concepts/nl_safety_policies.md, "What it is not"). Before this fix,
`apyrobo policy add "never exceed 0.5 m/s"` printed "Severity: hard" and the
`--severity` help said "'hard' blocks", so a new user could believe the robot
was now limited to 0.5 m/s while `apyrobo execute` still moved it at any speed.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

from apyrobo.cli import cmd_policy


def _args(sub: str, db: str, **kw) -> argparse.Namespace:
    base = {"policy_command": sub, "db": db, "json": False, "description": "",
            "severity": "hard", "policy_id": "", "action": "", "all": False}
    base.update(kw)
    return argparse.Namespace(**base)


def test_speed_rule_says_not_applied_and_names_the_mcp_flag(tmp_path, capsys) -> None:
    cmd_policy(_args("add", str(tmp_path / "p.db"), description="never exceed 0.5 m/s"))
    out = capsys.readouterr()
    assert "Applied to motion: no" in out.out
    assert "apyrobo execute and apyrobo mcp do not" in out.out
    assert "apyrobo mcp --max-speed 0.5" in out.out
    assert out.err == ""


def test_speed_hint_uses_the_converted_m_s_value(tmp_path, capsys) -> None:
    cmd_policy(_args("add", str(tmp_path / "p.db"), description="never go faster than 3.6 km/h"))
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1].endswith("apyrobo mcp --max-speed 1")


def test_zone_rule_points_at_no_go(tmp_path, capsys) -> None:
    cmd_policy(_args("add", str(tmp_path / "p.db"), description="never enter the server room"))
    out = capsys.readouterr().out
    assert "Applied to motion: no" in out
    assert "apyrobo mcp --no-go X_MIN,Y_MIN,X_MAX,Y_MAX" in out


def test_battery_rule_says_not_applied_without_a_flag_it_lacks(tmp_path, capsys) -> None:
    cmd_policy(_args("add", str(tmp_path / "p.db"), description="always keep 20% battery"))
    out = capsys.readouterr().out
    assert "Applied to motion: no" in out
    assert "To enforce it on every move" not in out


def test_json_says_not_applied(tmp_path, capsys) -> None:
    cmd_policy(_args("add", str(tmp_path / "p.db"), description="never exceed 0.5 m/s", json=True))
    data = json.loads(capsys.readouterr().out)
    assert data["applied_to_motion"] is False
    assert data["checked"] is True


def test_severity_help_no_longer_claims_hard_blocks() -> None:
    add_help = subprocess.run(
        [sys.executable, "-m", "apyrobo", "policy", "add", "--help"],
        capture_output=True, text=True, check=True,
    ).stdout
    flat = " ".join(add_help.split())
    assert "'hard' blocks" not in flat
    assert "nothing blocks motion on it" in flat
