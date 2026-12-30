"""Keep llms.txt honest: an agent reading it should find the MCP server."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from apyrobo import mcp_server

ROOT = Path(__file__).resolve().parent.parent


def _text() -> str:
    return (ROOT / "llms.txt").read_text(encoding="utf-8")


def test_the_mcp_server_comes_before_everything_else():
    text = _text()
    assert text.index("## MCP server") < text.index("## Python framework")
    assert text.index("apyrobo mcp") < text.index("## Python framework")


def test_it_gives_the_try_out_the_config_command_and_the_guide():
    text = _text()
    assert "apyrobo mcp --max-speed 0.5 --no-go 2,2,4,4" in text
    assert "apyrobo mcp config claude-desktop" in text
    assert "(docs/mcp.md)" in text


def test_the_llm_planner_flags_it_names_are_real(monkeypatch, capsys):
    from apyrobo.cli import main
    from apyrobo.llm_models import DEFAULT_ANTHROPIC_MODEL, DEFAULT_OPENAI_MODEL

    text = " ".join(_text().split())
    for flag in ("--provider claude", "--provider llm", "--model"):
        assert flag in text, flag
    assert f"`{DEFAULT_ANTHROPIC_MODEL}`" in text
    assert f"`{DEFAULT_OPENAI_MODEL}`" in text
    assert "apyrobo mcp --provider llm config <client>" in text
    monkeypatch.setattr("sys.argv", ["apyrobo", "mcp", "--help"])
    with pytest.raises(SystemExit):
        main()
    help_text = capsys.readouterr().out
    assert "--provider" in help_text
    assert "--model" in help_text


def test_it_names_every_tool_the_server_has():
    server = mcp_server.build_server(robot_uri="mock://llms-tools")
    text = _text()
    missing = [t["name"] for t in server.toolbox.list_tools() if f"`{t['name']}`" not in text]
    assert not missing, f"llms.txt does not name tools {missing}"


def test_it_says_what_the_server_does_not_guarantee():
    text = _text()
    assert "not a certified safety system" in text
    assert "policy, not live sensors" in text
    assert "e-stops" in text


def test_it_makes_no_claim_that_safety_cannot_be_bypassed():
    assert "bypassed" not in _text().lower()


def test_every_relative_link_resolves():
    links = re.findall(r"\]\((?!https?:)([^)]+)\)", _text())
    assert links
    missing = [link for link in links if not (ROOT / link.split("#")[0]).exists()]
    assert not missing, f"llms.txt links to missing files {missing}"


def _section(title: str) -> str:
    text = _text()
    start = text.index(title)
    end = text.find("\n## ", start + len(title))
    return text[start:] if end == -1 else text[start:end]


def test_the_quick_start_runs_and_moves_the_robot():
    section = _section("## Quick start")
    block = re.search(r"```python\n(.*?)```", section, re.S).group(1)
    scope: dict = {}
    exec(compile(block, "llms.txt", "exec"), scope)
    assert scope["result"].status.value == "completed"
    assert len(scope["plan"].skills) >= 1
    assert scope["robot"].get_position() != (0.0, 0.0)


def test_every_adapter_scheme_it_names_is_registered():
    import importlib

    from apyrobo.core.adapters import _ADAPTER_REGISTRY

    section = _section("### Hardware adapter pattern")
    for module in re.findall(r"`import (apyrobo[\w.]+)`", section):
        importlib.import_module(module)
    schemes = re.findall(r"`(\w+)://", section)
    assert schemes
    missing = [s for s in schemes if s not in _ADAPTER_REGISTRY]
    assert not missing, f"llms.txt names adapter schemes with no adapter: {missing}"


def test_it_names_every_client_mcp_config_supports():
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "-m", "apyrobo.cli", "mcp", "config", "--help"],
        capture_output=True, text=True, timeout=60, check=True,
    ).stdout
    choices = re.search(r"\{(claude-desktop,[a-z,-]+)\}", out).group(1).split(",")
    assert "claude-desktop" in choices
    text = _text()
    missing = [c for c in choices if f"`{c}`" not in text]
    assert not missing, f"llms.txt does not name mcp config clients {missing}"


def test_it_names_every_client_mcp_config_prints():
    from apyrobo.mcp_clients import CLIENTS

    match = re.search(r"The client\ncan be (.*?):\n", _text(), re.S)
    assert match, "llms.txt lost its list of mcp config clients"
    named = re.findall(r"`([\w-]+)`", match.group(1))
    assert sorted(named) == sorted(CLIENTS), (
        f"llms.txt names clients {named}, apyrobo mcp config has {list(CLIENTS)}"
    )


def test_its_stop_claim_matches_what_docs_mcp_says_ci_tests():
    text = _text()
    assert "not on Nav2" not in text
    assert "Nav2 goal in Gazebo" in text
    docs = " ".join((ROOT / "docs" / "mcp.md").read_text(encoding="utf-8").split())
    assert "a `stop` during a real Nav2 goal in Gazebo" in docs


def test_it_never_names_unitree_without_saying_it_cannot_move_yet():
    # UnitreeAdapter.move and rotate raise NotImplementedError; an agent told
    # to walk a Go2 should learn that here, not from the traceback.
    paragraphs = [p for p in _text().split("\n\n") if re.search(r"unitree://|Unitree Go2", p)]
    assert paragraphs, "llms.txt no longer names unitree://; drop this test"
    for paragraph in paragraphs:
        flat = " ".join(paragraph.split())
        assert "`move` and `rotate` are not supported yet" in flat, (
            f"llms.txt names Unitree without its motion limit: {flat[:120]!r}"
        )


def test_it_tells_agents_plan_task_estimates_how_long_a_plan_takes():
    # plan_task returns duration_estimate for the drives in a plan; an agent
    # reading llms.txt should know to ask before it moves, and that ros2://
    # gives no number.
    flat = " ".join(_section("## MCP server").split())
    assert "`duration_estimate`" in flat
    assert "On `ros2://`, where Nav2 picks the route, it gives no number" in flat
    assert "(docs/mcp.md#what-the-agent-can-learn-about-the-robot)" in flat
    docs = (ROOT / "docs" / "mcp.md").read_text(encoding="utf-8")
    assert "\n## What the agent can learn about the robot\n" in docs
    assert "`duration_estimate`" in docs


def test_it_says_ros2_arrival_is_checked_with_arrival_note():
    text = _section("## MCP server")
    assert "`arrival`" in text
    assert "`arrival_note`" in text
    assert "0.25 m" in text


def test_it_says_null_coordinates_next_to_a_place_count_as_not_sent():
    text = _section("## MCP server")
    assert "null `x` or `y` counts as not sent" in text
