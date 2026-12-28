"""``apyrobo mcp config lmstudio`` and ``apyrobo mcp config goose``.

LM Studio's MCP docs (lmstudio.ai/docs/app/mcp, read 2026-12-28) keep servers
in ``mcp.json`` (``~/.lmstudio/mcp.json``; ``%USERPROFILE%\\.lmstudio\\mcp.json``
on Windows), which "follows Cursor's mcp.json notation": ``mcpServers`` with
``command`` and ``args``. Goose's config-files guide
(block.github.io/goose/docs/guides/config-files, read 2026-12-28) keeps them
in ``config.yaml`` under ``extensions``, a stdio one as ``name``, ``type``,
``cmd``, ``args``, ``enabled``, ``timeout`` and ``envs``, and takes
``goose session --with-extension "<command>"`` for one session.
"""

from __future__ import annotations

import io
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from apyrobo import mcp_clients
from apyrobo.mcp_clients import GIT_SOURCE

DOC = Path(__file__).resolve().parent.parent / "docs" / "mcp.md"


def _args(**kw):
    base = dict(client="lmstudio", launcher="auto", name="apyrobo", cfg_robot=None,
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


def test_lmstudio_prints_the_cursor_shaped_entry(tmp_path, before_pypi):
    uvx = tmp_path / "uvx"
    uvx.write_text("")
    code, out, err = _run(_args(cfg_max_speed=0.5, cfg_no_go=["2,2,4,4"]), {"uvx": str(uvx)})
    assert code == 0, err
    assert json.loads(out) == {"mcpServers": {"apyrobo": {
        "command": str(uvx.resolve()),
        "args": ["--from", GIT_SOURCE, "apyrobo", "mcp", "--max-speed", "0.5",
                 "--no-go", "2,2,4,4"],
    }}}
    _, cursor, _ = _run(_args(client="cursor", cfg_max_speed=0.5, cfg_no_go=["2,2,4,4"]),
                        {"uvx": str(uvx)})
    assert json.loads(out) == json.loads(cursor)


@pytest.mark.parametrize("platform, path", [
    ("darwin", "~/.lmstudio/mcp.json"),
    ("linux", "~/.lmstudio/mcp.json"),
    ("win32", r"%USERPROFILE%\.lmstudio\mcp.json"),
])
def test_lmstudio_location_per_os(platform, path):
    where = mcp_clients.config_location("lmstudio", platform)
    assert where.startswith(path + " ")
    assert "Edit mcp.json" in where


def test_lmstudio_hints_say_it_was_not_tried():
    code, _, err = _run(_args(launcher="uvx"))
    assert code == 0
    assert "Merge this into: " in err and ".lmstudio" in err
    assert 'Keep any other servers already under "mcpServers".' in err
    assert "not tried in LM Studio itself" in err


def test_goose_prints_an_extensions_entry(tmp_path, before_pypi):
    uvx = tmp_path / "uvx"
    uvx.write_text("")
    code, out, err = _run(_args(client="goose", cfg_max_speed=0.5, cfg_no_go=["2,2,4,4"]),
                          {"uvx": str(uvx)})
    assert code == 0, err
    assert yaml.safe_load(out) == {"extensions": {"apyrobo": {
        "name": "apyrobo", "type": "stdio", "cmd": str(uvx.resolve()),
        "args": ["--from", GIT_SOURCE, "apyrobo", "mcp", "--max-speed", "0.5",
                 "--no-go", "2,2,4,4"],
        "enabled": True, "timeout": 300, "envs": {},
    }}}


def test_goose_entry_keeps_odd_names_and_values_as_strings():
    code, out, err = _run(_args(client="goose", launcher="uvx", name="tb4: lab",
                                cfg_max_speed=0.5))
    assert code == 0, err
    block = yaml.safe_load(out)
    entry = block["extensions"]["tb4: lab"]
    assert entry["name"] == "tb4: lab"
    assert all(isinstance(a, str) for a in entry["args"])


def test_goose_hints_give_the_one_session_line():
    code, out, err = _run(_args(client="goose", launcher="uvx", cfg_max_speed=0.5))
    assert code == 0, err
    entry = yaml.safe_load(out)["extensions"]["apyrobo"]
    assert "Merge this into: ~/.config/goose/config.yaml" in err
    assert 'Keep any other servers already under "extensions".' in err
    [line] = [x for x in err.splitlines() if x.startswith("Or, for one session only, run: ")]
    argv = shlex.split(line.split("run: ", 1)[1])
    assert argv[:3] == ["goose", "session", "--with-extension"]
    assert shlex.split(argv[3]) == [entry["cmd"], *entry["args"]]
    assert "not tried in Goose itself" in err


def test_goose_location_on_windows():
    assert mcp_clients.config_location("goose", "win32") == \
        r"%APPDATA%\Block\goose\config\config.yaml"


def test_goose_ros2_hint_uses_goose_keys():
    code, _, err = _run(_args(client="goose", launcher="apyrobo", cfg_robot="ros2://tb3"),
                        {"apyrobo": "/usr/bin/apyrobo"})
    assert code == 0, err
    assert "cmd: bash" in err
    assert '"command": "bash"' not in err


@pytest.mark.parametrize("client", ["lmstudio", "goose"])
def test_both_keep_confirm_moves_and_check_flags(client):
    # Elicitation is not documented either way, so the flag is not refused.
    assert client not in mcp_clients.NO_ELICITATION
    code, out, err = _run(_args(client=client, launcher="uvx", cfg_confirm_moves=True))
    assert code == 0, err
    assert "--confirm-moves" in out
    code, out, err = _run(_args(client=client, cfg_max_speed=-1.0))
    assert code == 1 and out == ""
    assert "--max-speed must be positive" in err


def test_docs_have_a_section_for_each():
    text = DOC.read_text(encoding="utf-8")
    assert "### LM Studio" in text and "### Goose" in text
    assert "`apyrobo mcp config lmstudio`" in text
    assert "`apyrobo mcp config goose`" in text
    assert "we have not tried it with LM Studio" in text
    assert "we have not tried it with Goose" in text


@pytest.mark.parametrize("client, key", [("lmstudio", "mcpServers"), ("goose", "extensions")])
def test_cli_accepts_both(tmp_path, client, key):
    exe = tmp_path / "apyrobo"
    exe.write_text("")
    exe.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ.get('PATH', '')}"}
    result = subprocess.run(
        [sys.executable, "-m", "apyrobo.cli", "mcp", "--max-speed", "0.5", "config", client,
         "--launcher", "apyrobo"],
        capture_output=True, text=True, cwd=tmp_path, timeout=60, env=env,
    )
    assert result.returncode == 0, result.stderr
    assert list(yaml.safe_load(result.stdout)) == [key]
