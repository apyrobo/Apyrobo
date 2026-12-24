"""move_to with null coordinates: a place next to x/y null drives to the place.

Models often send every field of a tool's schema and fill the unused ones with
null. move_to(place='kitchen', x=None, y=None) used to be refused as "either
place or x and y, not both", and move_to(x=None, y=1) said x was missing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from apyrobo.mcp_server import build_server

POLICY = """\
places:
  kitchen: [4.0, 1.5]
"""


@pytest.fixture
def policy(tmp_path: Path) -> Path:
    path = tmp_path / "policy.yaml"
    path.write_text(POLICY, encoding="utf-8")
    return path


def call(server, tool: str, **arguments) -> dict:
    return server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": tool, "arguments": arguments},
    })["result"]


def text(result: dict) -> str:
    return result["content"][0]["text"]


def position(server) -> tuple[float, float]:
    here = json.loads(text(call(server, "robot_status")))["position"]
    return here["x"], here["y"]


@pytest.mark.parametrize(
    "nulls", [{"x": None, "y": None}, {"x": None}, {"y": None}, {"x": None, "speed": None}],
)
def test_a_place_with_null_coordinates_drives_to_the_place(policy: Path, nulls: dict) -> None:
    server = build_server("mock://x", policy_file=policy)
    result = call(server, "move_to", place="kitchen", **nulls)
    assert not result["isError"], text(result)
    assert json.loads(text(result))["requested"]["place"] == "kitchen"
    assert position(server) == (4.0, 1.5)


def test_a_place_with_a_real_coordinate_is_still_refused(policy: Path) -> None:
    server = build_server("mock://x", policy_file=policy)
    result = call(server, "move_to", place="kitchen", x=1.0, y=None)
    assert result["isError"]
    assert "either place or x and y" in text(result)
    assert position(server) == (0.0, 0.0)


@pytest.mark.parametrize("policy_file", [False, True])
def test_a_null_coordinate_is_named_as_null_not_missing(policy: Path, policy_file: bool) -> None:
    server = build_server("mock://x", policy_file=policy if policy_file else None)
    result = call(server, "move_to", x=None, y=1.0)
    assert result["isError"]
    assert text(result) == "Argument 'x' must be a number, got null."
    assert position(server) == (0.0, 0.0)


def test_a_missing_coordinate_still_says_missing() -> None:
    server = build_server("mock://x")
    result = call(server, "move_to", y=1.0)
    assert result["isError"]
    assert text(result) == "Missing required argument 'x'."


def test_a_null_optional_speed_still_means_the_default() -> None:
    server = build_server("mock://x")
    result = call(server, "move_to", x=1.0, y=2.0, speed=None)
    assert not result["isError"], text(result)
    assert position(server) == (1.0, 2.0)
