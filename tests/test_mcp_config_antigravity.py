"""``apyrobo mcp config antigravity``: the entry for Antigravity CLI's mcp_config.json.

Antigravity's MCP docs (antigravity.google/docs/mcp?tab=cli, read 2026-11-29)
put stdio servers under a top-level ``mcpServers`` key, each with
``command``, ``args`` and optional ``env``/``cwd``, in
``~/.gemini/config/mcp_config.json`` or ``<workspace>/.agents/mcp_config.json``.
They document no ``mcp add`` command, and MCP tools with no permission set run
in "Ask" mode.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from apyrobo import mcp_clients
from apyrobo.mcp_clients import GIT_SOURCE

DOC = Path(__file__).resolve().parent.parent / "docs" / "mcp.md"


def _args(**kw):
    base = dict(client="antigravity", launcher="auto", name="apyrobo", cfg_robot=None,
                cfg_policy=None, cfg_policy_file=None, cfg_max_speed=None, cfg_no_go=None)
    base.update(kw)
    return SimpleNamespace(**base)


def _run(args, found=None):
    out, err = io.StringIO(), io.StringIO()
    code = mcp_clients.main(args, stdout=out, stderr=err,
                            which=lambda name: (found or {}).get(name))
    return code, out.getvalue(), err.getvalue()


@pytest.fixture
def before_pypi(monkeypatch):
    monkeypatch.setattr(mcp_clients, "__version__", "4.1.0")


def test_antigravity_prints_an_mcp_servers_entry(tmp_path, before_pypi):
    uvx = tmp_path / "uvx"
    uvx.write_text("")
    code, out, err = _run(_args(cfg_max_speed=0.5, cfg_no_go=["2,2,4,4"]), {"uvx": str(uvx)})
    assert code == 0, err
    block = json.loads(out)
    assert list(block) == ["mcpServers"]
    assert block["mcpServers"]["apyrobo"] == {
        "command": str(uvx.resolve()),
        "args": ["--from", GIT_SOURCE, "apyrobo", "mcp", "--max-speed", "0.5",
                 "--no-go", "2,2,4,4"],
    }


def test_antigravity_entry_is_the_claude_desktop_entry():
    _, desktop, _ = _run(_args(client="claude-desktop", launcher="uvx", cfg_max_speed=0.5))
    _, antigravity, _ = _run(_args(launcher="uvx", cfg_max_speed=0.5))
    assert json.loads(desktop) == json.loads(antigravity)


def test_antigravity_hints_name_both_files_and_ask_mode():
    code, _, err = _run(_args(launcher="uvx", name="tb4"))
    assert code == 0
    assert "Merge this into: ~/.gemini/config/mcp_config.json" in err
    assert "<workspace>/.agents/mcp_config.json" in err
    assert 'Keep any other servers already under "mcpServers".' in err
    assert "/mcp" in err
    assert '"Ask" mode' in err
    assert "mcp(tb4/move_to)" in err
    assert "gemini mcp add" not in err


def test_antigravity_keeps_confirm_moves():
    # Elicitation is not documented either way, so the flag is not refused.
    code, out, err = _run(_args(launcher="uvx", cfg_confirm_moves=True))
    assert code == 0, err
    assert "--confirm-moves" in json.loads(out)["mcpServers"]["apyrobo"]["args"]


def test_antigravity_checks_flags_like_every_client():
    code, out, err = _run(_args(cfg_max_speed=-1.0))
    assert code == 1 and out == ""
    assert "--max-speed must be positive" in err


def test_antigravity_over_ssh_runs_the_server_on_the_robot():
    code, out, err = _run(_args(cfg_ssh="robot", cfg_robot="mock://tb"),
                          {"ssh": "/usr/bin/ssh"})
    assert code == 0, err
    entry = json.loads(out)["mcpServers"]["apyrobo"]
    assert entry["command"] == str(Path("/usr/bin/ssh").resolve())
    assert entry["args"][-1] == "apyrobo mcp --robot mock://tb"


def test_docs_section_names_the_files_and_the_command():
    text = DOC.read_text(encoding="utf-8")
    start = text.index("### Antigravity CLI")
    section = text[start:text.index("\n### ", start + 1)]
    assert "~/.gemini/config/mcp_config.json" in section
    assert "<workspace>/.agents/mcp_config.json" in section
    assert "`apyrobo mcp config antigravity`" in section
    assert re.search(r"\]\(https://antigravity\.google/docs/mcp", section)
    assert "not covered here yet" not in text


def test_cli_accepts_antigravity(tmp_path):
    exe = tmp_path / "apyrobo"
    exe.write_text("")
    exe.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ.get('PATH', '')}"}
    result = subprocess.run(
        [sys.executable, "-m", "apyrobo.cli", "mcp", "--max-speed", "0.5", "config",
         "antigravity", "--launcher", "apyrobo"],
        capture_output=True, text=True, cwd=tmp_path, timeout=60, env=env,
    )
    assert result.returncode == 0, result.stderr
    expected = Path(mcp_clients._own_script() or exe).resolve()
    assert json.loads(result.stdout)["mcpServers"]["apyrobo"] == {
        "command": str(expected), "args": ["mcp", "--max-speed", "0.5"]}
    assert "mcp_config.json" in result.stderr
