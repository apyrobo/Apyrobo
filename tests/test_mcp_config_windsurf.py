"""``apyrobo mcp config windsurf``: the entry for Windsurf Cascade's mcp_config.json.

Windsurf's docs (docs.windsurf.com/llms-full.txt, read 2026-12-10) put
Cascade's MCP servers in ``~/.codeium/windsurf/mcp_config.json`` under a
top-level ``mcpServers`` key, with ``command``, ``args`` and an optional
``env`` for a stdio server. They give no per-OS path beyond ``~``. Devin
Local reads a different file, which this command does not print.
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

from apyrobo import mcp_clients
from apyrobo.mcp_clients import GIT_SOURCE

DOC = Path(__file__).resolve().parent.parent / "docs" / "mcp.md"


def _args(**kw):
    base = dict(client="windsurf", launcher="auto", name="apyrobo", cfg_robot=None,
                cfg_policy=None, cfg_policy_file=None, cfg_max_speed=None, cfg_no_go=None)
    base.update(kw)
    return SimpleNamespace(**base)


def _run(args, found=None):
    out, err = io.StringIO(), io.StringIO()
    code = mcp_clients.main(args, stdout=out, stderr=err,
                            which=lambda name: (found or {}).get(name))
    return code, out.getvalue(), err.getvalue()


def test_windsurf_prints_an_mcp_servers_entry(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_clients, "__version__", "4.1.0")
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


def test_windsurf_command_and_args_are_the_claude_desktop_ones():
    _, desktop, _ = _run(_args(client="claude-desktop", launcher="uvx", cfg_max_speed=0.5))
    _, windsurf, _ = _run(_args(launcher="uvx", cfg_max_speed=0.5))
    assert json.loads(windsurf) == json.loads(desktop)


def test_windsurf_hints_name_the_file_and_say_it_is_for_cascade():
    code, _, err = _run(_args(launcher="uvx", cfg_max_speed=0.5))
    assert code == 0
    assert "Merge this into: ~/.codeium/windsurf/mcp_config.json" in err
    assert 'Keep any other servers already under "mcpServers".' in err
    assert "Cascade" in err and "Devin Local" in err


def test_windsurf_location_is_the_same_on_every_os():
    # The docs give only the "~" path, so no OS gets a guessed one.
    paths = {mcp_clients.config_location("windsurf", p) for p in ("darwin", "linux", "win32")}
    assert paths == {"~/.codeium/windsurf/mcp_config.json"}


def test_windsurf_keeps_confirm_moves():
    # Elicitation is not documented either way, so the flag is not refused.
    assert "windsurf" not in mcp_clients.NO_ELICITATION
    code, out, err = _run(_args(launcher="uvx", cfg_confirm_moves=True))
    assert code == 0, err
    assert "--confirm-moves" in json.loads(out)["mcpServers"]["apyrobo"]["args"]


def test_windsurf_checks_flags_like_every_client():
    code, out, err = _run(_args(cfg_max_speed=-1.0))
    assert code == 1 and out == ""
    assert "--max-speed must be positive" in err


def test_windsurf_over_ssh_runs_the_server_on_the_robot():
    code, out, err = _run(_args(cfg_ssh="robot", cfg_robot="mock://tb"),
                          {"ssh": "/usr/bin/ssh"})
    assert code == 0, err
    entry = json.loads(out)["mcpServers"]["apyrobo"]
    assert entry["command"] == str(Path("/usr/bin/ssh").resolve())
    assert entry["args"][-1] == "apyrobo mcp --robot mock://tb"


def _doc_section() -> str:
    text = DOC.read_text(encoding="utf-8")
    start = text.index("### Windsurf")
    return text[start:text.index("\n### ", start + 1)]


def test_docs_section_names_the_file_the_command_and_the_limits():
    section = _doc_section()
    assert "`~/.codeium/windsurf/mcp_config.json`" in section
    assert "same `mcpServers` block as Claude Desktop's" in section
    assert "`apyrobo mcp config windsurf`" in section
    assert "Cascade" in section and "Devin Local" in section
    assert "not tried it with Windsurf itself" in section
    assert re.search(r"\]\(https://docs\.windsurf\.com/", section)


def test_cli_accepts_windsurf(tmp_path):
    exe = tmp_path / "apyrobo"
    exe.write_text("")
    exe.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ.get('PATH', '')}"}
    result = subprocess.run(
        [sys.executable, "-m", "apyrobo.cli", "mcp", "--max-speed", "0.5", "config",
         "windsurf", "--launcher", "apyrobo"],
        capture_output=True, text=True, cwd=tmp_path, timeout=60, env=env,
    )
    assert result.returncode == 0, result.stderr
    expected = Path(mcp_clients._own_script() or exe).resolve()
    assert json.loads(result.stdout)["mcpServers"]["apyrobo"] == {
        "command": str(expected), "args": ["mcp", "--max-speed", "0.5"]}
    assert "~/.codeium/windsurf/mcp_config.json" in result.stderr
