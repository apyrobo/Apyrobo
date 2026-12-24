"""The Claude Desktop bundle in packaging/mcpb: manifest fields and settings-to-flags mapping.

Claude Desktop hands the bundle's settings to src/server.py as environment
variables, booleans as "true"/"false" strings, and an optional setting the
user left empty may arrive as "" or as its unreplaced placeholder. The entry
script must turn them into the same flags ``apyrobo mcp`` takes on a shell.
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

BUNDLE = Path(__file__).resolve().parent.parent / "packaging" / "mcpb"


def _server():
    spec = importlib.util.spec_from_file_location("mcpb_server", BUNDLE / "src" / "server.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def manifest():
    return json.loads((BUNDLE / "manifest.json").read_text(encoding="utf-8"))


def test_manifest_is_a_uv_bundle_for_claude_desktop(manifest):
    assert manifest["manifest_version"] == "0.4"
    server = manifest["server"]
    assert server["type"] == "uv"
    assert server["entry_point"] == "src/server.py"
    assert (BUNDLE / server["entry_point"]).is_file()
    assert server["mcp_config"]["command"] == "uv"
    assert server["mcp_config"]["args"] == ["run", "--directory", "${__dirname}", "src/server.py"]
    assert manifest["compatibility"]["platforms"] == ["darwin", "win32"]
    assert manifest["compatibility"]["runtimes"]["python"] == ">=3.10"
    # A uv bundle must not ship its own environment.
    assert not (BUNDLE / "server" / "lib").exists()
    assert not (BUNDLE / "server" / "venv").exists()


def test_every_env_setting_names_a_user_config_key(manifest):
    keys = set(manifest["user_config"])
    env = manifest["server"]["mcp_config"]["env"]
    used = {re.fullmatch(r"\$\{user_config\.(\w+)\}", v).group(1) for v in env.values()}
    assert used == keys


def test_defaults_start_on_mock_and_do_not_ask_for_confirmation(manifest):
    cfg = manifest["user_config"]
    assert cfg["robot_uri"]["default"] == "mock://turtlebot4"
    assert cfg["robot_uri"]["required"] is True
    # Claude Desktop's elicitation support is not confirmed (docs/mcp.md), and
    # --confirm-moves refuses every move on a client that cannot ask.
    assert cfg["confirm_moves"]["type"] == "boolean"
    assert cfg["confirm_moves"]["default"] is False
    for optional in ("no_go", "policy_file", "audit_log"):
        assert cfg[optional]["required"] is False


def test_tool_list_matches_the_server(manifest):
    from apyrobo.mcp_server import build_server

    served = {tool["name"] for tool in build_server("mock://turtlebot4").toolbox.list_tools()}
    listed = {tool["name"] for tool in manifest["tools"]}
    assert listed == served


def test_pyproject_depends_on_apyrobo():
    text = (BUNDLE / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'"apyrobo @ git\+https://github\.com/apyrobo/Apyrobo@[0-9a-f]{40}"', text)


def test_empty_settings_give_the_plain_mock_server():
    server = _server()
    assert server.build_argv({}) == ["mcp", "--robot", "mock://turtlebot4"]
    placeholders = {
        name: f"${{user_config.{key}}}"
        for name, key in [
            ("APYROBO_ROBOT", "robot_uri"), ("APYROBO_MAX_SPEED", "max_speed"),
            ("APYROBO_NO_GO", "no_go"), ("APYROBO_POLICY_FILE", "policy_file"),
            ("APYROBO_CONFIRM_MOVES", "confirm_moves"), ("APYROBO_AUDIT_LOG", "audit_log"),
            ("APYROBO_CHECK_ZONES_DURING_MOVE", "check_zones_during_move"),
        ]
    }
    assert server.build_argv(placeholders) == ["mcp", "--robot", "mock://turtlebot4"]
    blanks = {name: "" for name in placeholders}
    assert server.build_argv(blanks) == ["mcp", "--robot", "mock://turtlebot4"]


def test_every_setting_maps_to_its_flag():
    server = _server()
    argv = server.build_argv({
        "APYROBO_ROBOT": "ros2://turtlebot4",
        "APYROBO_MAX_SPEED": "0.3",
        "APYROBO_NO_GO": "2,2,4,4; -1, -1, 0, 0 ;",
        "APYROBO_POLICY_FILE": "/home/me/policy.yaml",
        "APYROBO_CONFIRM_MOVES": "true",
        "APYROBO_CHECK_ZONES_DURING_MOVE": "true",
        "APYROBO_AUDIT_LOG": "/home/me/audit.jsonl",
    })
    assert argv == [
        "mcp", "--robot", "ros2://turtlebot4",
        "--policy-file", "/home/me/policy.yaml",
        "--max-speed", "0.3",
        "--no-go", "2,2,4,4", "--no-go", "-1,-1,0,0",
        "--confirm-moves",
        "--check-zones-during-move",
        "--audit-log", "/home/me/audit.jsonl",
    ]


@pytest.mark.parametrize("value", ["false", "False", "", "0"])
def test_confirm_moves_only_on_true(value):
    assert "--confirm-moves" not in _server().build_argv({"APYROBO_CONFIRM_MOVES": value})


@pytest.mark.parametrize("value", ["false", "False", "", "0"])
def test_check_zones_during_move_only_on_true(value):
    argv = _server().build_argv({"APYROBO_CHECK_ZONES_DURING_MOVE": value})
    assert "--check-zones-during-move" not in argv


def test_check_zones_during_move_setting_is_off_by_default(manifest):
    cfg = manifest["user_config"]["check_zones_during_move"]
    assert cfg["type"] == "boolean"
    assert cfg["default"] is False
    assert cfg["required"] is False
    assert cfg["title"] == "Stop a move that drives into a zone"
    env = manifest["server"]["mcp_config"]["env"]
    assert env["APYROBO_CHECK_ZONES_DURING_MOVE"] == "${user_config.check_zones_during_move}"


def test_argv_parses_with_the_real_cli():
    """The flags the bundle builds are ones `apyrobo mcp` accepts."""
    import argparse
    from unittest import mock

    from apyrobo import cli

    argv = _server().build_argv({
        "APYROBO_MAX_SPEED": "0.3",
        "APYROBO_NO_GO": "2,2,4,4",
        "APYROBO_CONFIRM_MOVES": "true",
        "APYROBO_CHECK_ZONES_DURING_MOVE": "true",
        "APYROBO_AUDIT_LOG": "audit.jsonl",
    })
    seen = {}

    def fake_mcp(args):
        seen["args"] = args

    with mock.patch.object(cli, "cmd_mcp", fake_mcp), mock.patch("sys.argv", ["apyrobo", *argv]):
        try:
            cli.main()
        except SystemExit as exc:  # pragma: no cover - a parse error fails the test
            raise AssertionError(f"apyrobo rejected {argv}: exit {exc.code}") from exc
    args = seen["args"]
    assert isinstance(args, argparse.Namespace)
    assert args.robot == "mock://turtlebot4"
    assert args.max_speed == 0.3
    assert args.no_go == ["2,2,4,4"]
    assert args.confirm_moves is True
    assert args.check_zones_during_move is True
    assert args.audit_log == "audit.jsonl"


def test_pinned_apyrobo_has_the_drive_time_zone_check():
    """The bundle passes --check-zones-during-move; the pinned commit must know it."""
    import subprocess

    text = (BUNDLE / "pyproject.toml").read_text(encoding="utf-8")
    sha = re.search(r"Apyrobo@([0-9a-f]{40})", text).group(1)
    repo = BUNDLE.parent.parent
    try:
        shown = subprocess.run(
            ["git", "show", f"{sha}:apyrobo/cli.py"],
            cwd=repo, capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("git is not available")
    if shown.returncode != 0:
        pytest.skip(f"pinned commit {sha[:7]} is not in this clone")
    assert '"--check-zones-during-move"' in shown.stdout


def test_pinned_apyrobo_knows_named_places():
    """The manifest says move_to takes a named place; the pinned commit must know them."""
    import subprocess

    text = (BUNDLE / "pyproject.toml").read_text(encoding="utf-8")
    sha = re.search(r"Apyrobo@([0-9a-f]{40})", text).group(1)
    repo = BUNDLE.parent.parent
    try:
        shown = subprocess.run(
            ["git", "show", f"{sha}:apyrobo/mcp_server.py"],
            cwd=repo, capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("git is not available")
    if shown.returncode != 0:
        pytest.skip(f"pinned commit {sha[:7]} is not in this clone")
    assert '"places"' in shown.stdout
    assert 'schema["properties"]["place"]' in shown.stdout


def test_pinned_apyrobo_reports_arrival_and_names_tools():
    """The pinned commit returns arrival/arrival_note on ros2:// and hints at a wrong tool name."""
    import subprocess

    text = (BUNDLE / "pyproject.toml").read_text(encoding="utf-8")
    sha = re.search(r"Apyrobo@([0-9a-f]{40})", text).group(1)
    repo = BUNDLE.parent.parent
    try:
        shown = subprocess.run(
            ["git", "show", f"{sha}:apyrobo/mcp_server.py"],
            cwd=repo, capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("git is not available")
    if shown.returncode != 0:
        pytest.skip(f"pinned commit {sha[:7]} is not in this clone")
    assert 'fields["arrival_note"]' in shown.stdout
    assert "this server has:" in shown.stdout
