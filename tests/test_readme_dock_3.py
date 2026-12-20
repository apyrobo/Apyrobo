"""The README's "deliver the package to dock 3" runs with the README's own policy file."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest
import yaml

from apyrobo import mcp_clients
from apyrobo.mcp_server import build_server

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
SENTENCE = "deliver the package to dock 3"


def _section() -> str:
    """From the diagram's sentence to the next image."""
    assert README.count(f'"{SENTENCE}"') == 1
    return README.split(f'"{SENTENCE}"', 1)[1].split("<p align", 1)[0]


def _policy_text() -> str:
    fence = re.search(r"```yaml\n(.*?)```", _section(), re.S)
    assert fence, "no policy file under the README's diagram"
    return fence.group(1)


@pytest.fixture
def server(tmp_path):
    path = tmp_path / "policy.yaml"
    path.write_text(_policy_text(), encoding="utf-8")
    return build_server(policy_file=path)


def _call(server, name, **arguments):
    return server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    })["result"]


def _position(server) -> tuple[float, float]:
    status = json.loads(_call(server, "robot_status")["content"][0]["text"])
    return status["position"]["x"], status["position"]["y"]


def test_the_sentence_drives_to_dock_3(server):
    result = _call(server, "execute_task", task=SENTENCE)
    assert not result.get("isError"), result
    assert json.loads(result["content"][0]["text"])["status"] == "completed"
    assert _position(server) == tuple(yaml.safe_load(_policy_text())["places"]["dock 3"])


def test_a_place_the_file_does_not_name_is_refused(server):
    before = _position(server)
    result = _call(server, "execute_task", task="deliver the package to dock 4")
    assert result["isError"] is True
    assert "dock 3" in result["content"][0]["text"]  # the known places are listed
    assert _position(server) == before


def test_the_command_installs_from_github_and_reads_the_policy_file():
    [command] = re.findall(r"`(uvx [^`]+)`", _section())
    assert shlex.split(command) == [
        "uvx", "--from", mcp_clients.GIT_SOURCE, "apyrobo", "mcp", "--policy-file", "policy.yaml",
    ]


def test_the_link_names_a_heading_in_the_docs():
    assert "(docs/mcp.md#name-the-places)" in _section()
    assert "\n### Name the places\n" in (ROOT / "docs/mcp.md").read_text(encoding="utf-8")
