"""``apyrobo mcp config`` carries the drive-time zone check into the printed config.

``--check-zones-during-move`` and ``--watchdog-interval`` were parsed on
``apyrobo mcp`` only, so a user copying a config from ``apyrobo mcp config``
could switch the check on only by hand-editing the client's args.
"""

from __future__ import annotations

import io
import json
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest

from apyrobo import mcp_clients


def _args(**kw):
    base = dict(
        client="cursor", launcher="apyrobo", name="apyrobo",
        robot="mock://turtlebot4", policy=None, policy_file=None, max_speed=None,
        no_go=None, allow_area=None, confirm_moves=False, audit_log=None, provider="rule",
        max_move_seconds=None, check_zones_during_move=False, watchdog_interval=None,
        cfg_robot=None, cfg_policy=None, cfg_policy_file=None, cfg_max_speed=None,
        cfg_no_go=None, cfg_allow_area=None, cfg_confirm_moves=False, cfg_audit_log=None,
        cfg_max_move_seconds=None, cfg_check_zones_during_move=False,
        cfg_watchdog_interval=None,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def _which(name):
    return {"apyrobo": "/usr/bin/apyrobo", "ssh": "/usr/bin/ssh"}.get(name)


def _run(args):
    out, err = io.StringIO(), io.StringIO()
    code = mcp_clients.main(args, stdout=out, stderr=err, which=_which)
    return code, out.getvalue(), err.getvalue()


def _server_args(args):
    code, out, err = _run(args)
    assert code == 0, err
    return json.loads(out)["mcpServers"]["apyrobo"]["args"]


def test_off_by_default():
    assert _server_args(_args()) == ["mcp"]


@pytest.mark.parametrize("side", ["check_zones_during_move", "cfg_check_zones_during_move"])
def test_check_zones_on_either_side_reaches_the_config(side):
    args = _server_args(_args(no_go=["2,2,4,4"], **{side: True}))
    assert args == ["mcp", "--no-go", "2,2,4,4", "--check-zones-during-move"]


def test_interval_before_config_reaches_the_config():
    args = _server_args(_args(check_zones_during_move=True, watchdog_interval=0.5))
    assert args == ["mcp", "--check-zones-during-move", "--watchdog-interval", "0.5"]


def test_interval_after_config_wins():
    args = _server_args(_args(watchdog_interval=5.0, cfg_watchdog_interval=1.0))
    assert args == ["mcp", "--watchdog-interval", "1"]


def test_interval_without_the_zone_check_is_passed_as_the_server_takes_it():
    # apyrobo mcp accepts --watchdog-interval alone (it also times
    # --max-move-seconds), so the config does too and does not add the check.
    args = _server_args(_args(cfg_watchdog_interval=0.2))
    assert args == ["mcp", "--watchdog-interval", "0.2"]


@pytest.mark.parametrize("value", [0.1, 10.5, 0.0, -1.0, float("nan"), float("inf")])
def test_interval_the_server_would_refuse_is_refused(value):
    code, out, err = _run(_args(cfg_watchdog_interval=value))
    assert code == 1
    assert out == ""
    assert err.startswith("Error:") and "--watchdog-interval must be a number of seconds" in err


def test_ssh_config_passes_both_flags_to_the_remote_server():
    code, out, err = _run(_args(cfg_ssh="ubuntu@robot.local", cfg_ssh_setup=None,
                                cfg_robot="ros2://myrobot", cfg_check_zones_during_move=True,
                                cfg_watchdog_interval=0.5))
    assert code == 0, err
    remote = shlex.split(json.loads(out)["mcpServers"]["apyrobo"]["args"][-1])
    assert remote[-3:] == ["--check-zones-during-move", "--watchdog-interval", "0.5"]


@pytest.mark.parametrize("argv", [
    ["mcp", "--check-zones-during-move", "--watchdog-interval", "0.5",
     "config", "cursor", "--launcher", "apyrobo"],
    ["mcp", "config", "cursor", "--launcher", "apyrobo",
     "--check-zones-during-move", "--watchdog-interval", "0.5"],
])
def test_cli_prints_both_flags_on_either_side(argv):
    proc = subprocess.run([sys.executable, "-m", "apyrobo.cli", *argv],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    args = json.loads(proc.stdout)["mcpServers"]["apyrobo"]["args"]
    assert args[-3:] == ["--check-zones-during-move", "--watchdog-interval", "0.5"]

