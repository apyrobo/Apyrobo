"""``apyrobo mcp config claude-code|codex`` with ros2:// prints a command line to run.

Those clients get a ``<cli> mcp add`` line, not JSON, so the JSON-shaped
advice (``"command": "bash"`` with ``"args"``) did not fit what they print.
"""
from __future__ import annotations

import io
import shlex
from types import SimpleNamespace

import pytest

from apyrobo import mcp_clients

WRAP = '"command": "bash"'


def _run(**kw):
    base = dict(client="claude-code", launcher="apyrobo", name="apyrobo",
                cfg_robot="ros2://burger", cfg_policy=None, cfg_policy_file=None,
                cfg_max_speed=0.5, cfg_no_go=["2,2,4,4"])
    base.update(kw)
    out, err = io.StringIO(), io.StringIO()
    which = {"apyrobo": "/usr/bin/apyrobo", "uvx": "/usr/bin/uvx"}.get
    code = mcp_clients.main(SimpleNamespace(**base), stdout=out, stderr=err, which=which)
    return code, out.getvalue(), err.getvalue()


def _wrapped_line(err: str) -> list[str]:
    line = next(ln for ln in err.splitlines() if "ros2:// needs a sourced" in ln)
    return shlex.split(line.split("run this instead, with <distro> set to yours "
                                  "(jazzy, humble, ...): ", 1)[1])


@pytest.mark.parametrize("client,cli", [("claude-code", "claude"), ("codex", "codex")])
def test_command_line_clients_get_a_wrapped_command_not_json_advice(client, cli):
    code, out, err = _run(client=client)
    assert code == 0
    assert WRAP not in err
    argv = _wrapped_line(err)
    assert argv[:6] == [cli, "mcp", "add", "apyrobo", "--", "bash"]
    assert argv[6] == "-c"
    script = argv[7]
    assert script.startswith("source /opt/ros/<distro>/setup.bash && exec ")
    # the wrapped server is exactly the one the printed command starts
    printed = shlex.split(out.strip())
    assert shlex.split(script.split(" && exec ", 1)[1]) == printed[printed.index("--") + 1:]
    assert len(argv) == 8


def test_wrapped_command_keeps_name_and_limits():
    code, out, err = _run(name="my-bot", cfg_max_speed=0.3)
    assert code == 0
    argv = _wrapped_line(err)
    assert argv[3] == "my-bot"
    assert "--max-speed 0.3" in argv[7]
    assert "--no-go 2,2,4,4" in argv[7]


def test_uvx_launcher_still_gets_the_uvx_note():
    code, out, err = _run(launcher="uvx")
    assert code == 0
    assert "--with 'numpy<2'" in err
    assert "exec /usr/bin/uvx " in _wrapped_line(err)[7]


def test_json_clients_keep_the_json_advice():
    code, out, err = _run(client="cursor")
    assert code == 0
    assert WRAP in err
    assert "mcp add" not in err


def test_mock_robot_gets_no_ros_advice():
    code, out, err = _run(cfg_robot="mock://tb")
    assert code == 0
    assert "setup.bash" not in err


def test_ssh_config_keeps_the_ssh_setup_advice():
    which = {"ssh": "/usr/bin/ssh", "apyrobo": "/usr/bin/apyrobo"}.get
    args = SimpleNamespace(client="claude-code", launcher="apyrobo", name="apyrobo",
                           cfg_robot="ros2://burger", cfg_policy=None, cfg_policy_file=None,
                           cfg_max_speed=0.5, cfg_no_go=[], cfg_ssh="ubuntu@robot.local")
    out, err = io.StringIO(), io.StringIO()
    assert mcp_clients.main(args, stdout=out, stderr=err, which=which) == 0
    assert "--ssh-setup /opt/ros/<distro>/setup.bash" in err.getvalue()
    assert "run this instead" not in err.getvalue()
