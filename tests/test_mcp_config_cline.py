"""``apyrobo mcp config cline``: the entry for Cline's cline_mcp_settings.json.

Cline's docs (docs.cline.bot/mcp/configuring-mcp-servers and
docs.cline.bot/cline-cli/configuration.md, read 2026-11-30) put stdio servers
under a top-level ``mcpServers`` key with ``command``, ``args``, ``env``,
``disabled`` and ``autoApprove``; the CLI reads
``~/.cline/data/settings/cline_mcp_settings.json`` (or
``$CLINE_MCP_SETTINGS_PATH``) and also takes
``cline mcp add <name> --yes -- <command> <args...>``.
"""

from __future__ import annotations

import io
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from apyrobo import mcp_clients
from apyrobo.mcp_clients import GIT_SOURCE, Launch

DOC = Path(__file__).resolve().parent.parent / "docs" / "mcp.md"
ADD_PREFIX = "Or, with the Cline CLI, run instead: "


def _args(**kw):
    base = dict(client="cline", launcher="auto", name="apyrobo", cfg_robot=None,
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


def test_cline_prints_an_entry_that_auto_approves_nothing(tmp_path, before_pypi):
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
        "disabled": False,
        "autoApprove": [],
    }


def test_cline_command_and_args_are_the_claude_desktop_ones():
    _, desktop, _ = _run(_args(client="claude-desktop", launcher="uvx", cfg_max_speed=0.5))
    _, cline, _ = _run(_args(launcher="uvx", cfg_max_speed=0.5))
    d = json.loads(desktop)["mcpServers"]["apyrobo"]
    c = json.loads(cline)["mcpServers"]["apyrobo"]
    assert (c["command"], c["args"]) == (d["command"], d["args"])


def test_cline_hints_name_the_file_the_add_line_and_auto_approve():
    code, out, err = _run(_args(launcher="uvx", name="tb4", cfg_max_speed=0.5))
    assert code == 0
    assert "Merge this into: ~/.cline/data/settings/cline_mcp_settings.json" in err
    assert "$CLINE_MCP_SETTINGS_PATH" in err
    assert "Configure MCP Servers" in err
    assert 'Keep any other servers already under "mcpServers".' in err
    assert "move_to, rotate and execute_task" in err and '"autoApprove"' in err
    line = next(x for x in err.splitlines() if x.startswith(ADD_PREFIX))
    argv = shlex.split(line[len(ADD_PREFIX):])
    entry = json.loads(out)["mcpServers"]["tb4"]
    assert argv == ["cline", "mcp", "add", "tb4", "--yes", "--", entry["command"],
                    *entry["args"]]


def test_cline_add_line_quotes_for_windows():
    launch = Launch(r"C:\Program Files\uv\uvx.exe", ["--from", GIT_SOURCE, "apyrobo", "mcp"])
    line = mcp_clients.cline_add_command(launch, platform="win32")
    assert line.startswith('cline mcp add apyrobo --yes -- "C:\\Program Files\\uv\\uvx.exe"')


def test_cline_keeps_confirm_moves():
    # Elicitation is not documented either way, so the flag is not refused.
    code, out, err = _run(_args(launcher="uvx", cfg_confirm_moves=True))
    assert code == 0, err
    assert "--confirm-moves" in json.loads(out)["mcpServers"]["apyrobo"]["args"]


def test_cline_checks_flags_like_every_client():
    code, out, err = _run(_args(cfg_max_speed=-1.0))
    assert code == 1 and out == ""
    assert "--max-speed must be positive" in err


def test_cline_over_ssh_runs_the_server_on_the_robot():
    code, out, err = _run(_args(cfg_ssh="robot", cfg_robot="mock://tb"),
                          {"ssh": "/usr/bin/ssh"})
    assert code == 0, err
    entry = json.loads(out)["mcpServers"]["apyrobo"]
    assert entry["command"] == str(Path("/usr/bin/ssh").resolve())
    assert entry["args"][-1] == "apyrobo mcp --robot mock://tb"
    assert entry["autoApprove"] == []


def _doc_section() -> str:
    text = DOC.read_text(encoding="utf-8")
    start = text.index("### Cline")
    return text[start:text.index("\n### ", start + 1)]


def test_docs_section_matches_the_printed_entry(before_pypi):
    section = _doc_section()
    assert "~/.cline/data/settings/cline_mcp_settings.json" in section
    assert "CLINE_MCP_SETTINGS_PATH" in section
    assert "`apyrobo mcp config cline`" in section
    assert "cline mcp add apyrobo --yes --" in section
    assert "not tried it with Cline itself" in section
    assert re.search(r"\]\(https://docs\.cline\.bot/", section)
    body = section[section.index("```json") + len("```json"):]
    documented = json.loads(body[:body.index("```")])["mcpServers"]["apyrobo"]
    _, out, _ = _run(_args(launcher="uvx", cfg_max_speed=0.5, cfg_no_go=["2,2,4,4"]))
    printed = json.loads(out)["mcpServers"]["apyrobo"]
    assert documented == {**printed, "command": "uvx"}


def test_cli_accepts_cline(tmp_path):
    exe = tmp_path / "apyrobo"
    exe.write_text("")
    exe.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ.get('PATH', '')}"}
    result = subprocess.run(
        [sys.executable, "-m", "apyrobo.cli", "mcp", "--max-speed", "0.5", "config",
         "cline", "--launcher", "apyrobo"],
        capture_output=True, text=True, cwd=tmp_path, timeout=60, env=env,
    )
    assert result.returncode == 0, result.stderr
    expected = Path(mcp_clients._own_script() or exe).resolve()
    assert json.loads(result.stdout)["mcpServers"]["apyrobo"] == {
        "command": str(expected), "args": ["mcp", "--max-speed", "0.5"],
        "disabled": False, "autoApprove": []}
    assert "cline_mcp_settings.json" in result.stderr
