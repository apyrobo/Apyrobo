"""The Claude Desktop bundle's tool list stays in step with what apyrobo mcp serves.

Claude Desktop shows the manifest's ``tools`` before the server starts. When
move_to learned to take a place name from the policy file, the manifest still
said "Drive to x, y", so a bundle user had no hint that a name would do.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from apyrobo.mcp_server import build_server

MANIFEST = Path(__file__).resolve().parents[1] / "packaging" / "mcpb" / "manifest.json"

# A policy file that names places, as a bundle user can set through the
# "Policy file" setting; with it the server offers every argument it can.
POLICY = """\
name: home
places:
  kitchen: [4.0, 1.5]
"""


@pytest.fixture
def manifest_tools() -> list[dict]:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))["tools"]


@pytest.fixture
def policy(tmp_path: Path) -> Path:
    path = tmp_path / "policy.yaml"
    path.write_text(POLICY, encoding="utf-8")
    return path


def served_tools(**kwargs) -> list[dict]:
    server = build_server("mock://turtlebot4", **kwargs)
    reply = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    return reply["result"]["tools"]


def test_manifest_lists_the_served_tools_in_the_same_order(manifest_tools) -> None:
    assert [t["name"] for t in manifest_tools] == [t["name"] for t in served_tools()]


def test_every_manifest_tool_has_a_description(manifest_tools) -> None:
    for tool in manifest_tools:
        assert tool.get("description", "").strip(), tool["name"]


def test_arguments_offered_only_with_a_policy_file_are_named(manifest_tools, policy) -> None:
    # An argument that appears only when the policy file sets something (place,
    # today) is easy to miss in the manifest, so its name must be in the words.
    def arguments(tools: list[dict]) -> dict[str, set[str]]:
        return {t["name"]: set(t["inputSchema"]["properties"]) for t in tools}

    plain = arguments(served_tools())
    full = arguments(served_tools(policy_file=policy))
    described = {t["name"]: t["description"].lower() for t in manifest_tools}
    extra = {name: full[name] - plain[name] for name in full}
    assert extra["move_to"] == {"place"}
    for name, arguments in extra.items():
        for argument in arguments:
            assert argument in described[name], (name, argument)


def test_move_to_still_says_x_and_y(manifest_tools) -> None:
    move_to = next(t for t in manifest_tools if t["name"] == "move_to")
    assert "x, y" in move_to["description"]
    assert "safety policy" in move_to["description"]
