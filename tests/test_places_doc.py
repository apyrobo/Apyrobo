"""docs/mcp.md 'Name the places' and the first-robot guide say where a place's
numbers come from, link to each other, and describe files that work."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from apyrobo.mcp_server import build_server
from tests.test_changelog_highlights import _anchors

DOCS = Path(__file__).resolve().parent.parent / "docs"
GUIDE = DOCS / "first-real-robot.md"


def _section(path: Path, heading: str) -> str:
    text = path.read_text(encoding="utf-8")
    start = text.index(f"\n{heading}\n") + 1
    end = re.compile(r"^#{2,3} ", re.M).search(text, start + len(heading))
    assert end
    return text[start : end.start()]


def test_the_two_pages_link_to_each_other() -> None:
    places = _section(DOCS / "mcp.md", "### Name the places")
    link = re.search(r"\]\(first-real-robot\.md#([^)]+)\)", places)
    assert link and link[1] in _anchors(GUIDE)
    step_1 = _section(GUIDE, "## 1. Find your coordinates in the map frame")
    assert "Publish Point" in step_1 and "/clicked_point" in step_1
    assert "(mcp.md#name-the-places)" in _section(GUIDE, "## 2. Write a policy file")
    assert "name-the-places" in _anchors(DOCS / "mcp.md")


@pytest.mark.parametrize("name", ["kitchen", "galley"])
def test_a_second_name_for_the_same_spot_is_a_second_line(tmp_path: Path, name: str) -> None:
    places = _section(DOCS / "mcp.md", "### Name the places")
    block = re.search(r"```yaml\n(.*?)```", places, re.S)
    assert block and "  kitchen: [4.0, 1.5]\n" in block[1]
    path = tmp_path / "policy.yaml"
    path.write_text("name: home\n" + block[1] + "  galley: [4.0, 1.5]\n", encoding="utf-8")
    server = build_server("mock://turtlebot4", policy_file=path)

    def call(tool: str, arguments: dict) -> dict:
        return server.handle({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": tool, "arguments": arguments},
        })["result"]

    assert not call("execute_task", {"task": f"go to the {name}"})["isError"]
    status = json.loads(call("robot_status", {})["content"][0]["text"])
    position = status["position"]
    assert (position["x"], position["y"]) == (4.0, 1.5)
