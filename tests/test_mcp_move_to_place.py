"""move_to takes a place name from the policy file: move_to(place='kitchen').

Before, a model asked to go to the kitchen had to copy the two numbers out of
the server's instructions, and move_to(place=...) answered 'Unknown argument'.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from apyrobo.mcp_server import build_server

POLICY = """\
name: home
no_go_zones:
  - {x_min: 8.0, y_min: 8.0, x_max: 9.0, y_max: 9.0}
places:
  kitchen: [4.0, 1.5]
  dock 3: [5.0, 1.0]
  stairs: [8.5, 8.5]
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


def move_to_spec(server) -> dict:
    tools = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
    return next(t for t in tools if t["name"] == "move_to")


def test_the_schema_offers_place_only_with_named_places(policy: Path) -> None:
    named = move_to_spec(build_server("mock://x", policy_file=policy))
    schema = named["inputSchema"]
    assert schema["properties"]["place"]["enum"] == ["kitchen", "dock 3", "stairs"]
    assert schema["required"] == []
    assert "place" in named["description"]

    plain = move_to_spec(build_server("mock://x"))
    assert "place" not in plain["inputSchema"]["properties"]
    assert plain["inputSchema"]["required"] == ["x", "y"]
    assert "place" not in plain["description"]


def test_without_places_the_argument_is_still_unknown() -> None:
    server = build_server("mock://x")
    result = call(server, "move_to", place="kitchen")
    assert result["isError"]
    assert "Unknown argument 'place'" in text(result)
    assert position(server) == (0.0, 0.0)


@pytest.mark.parametrize("name", ["kitchen", "Kitchen", "the kitchen", "  KITCHEN "])
def test_a_place_drives_to_its_coordinates(policy: Path, name: str) -> None:
    server = build_server("mock://x", policy_file=policy)
    result = call(server, "move_to", place=name)
    assert not result["isError"], text(result)
    reply = json.loads(text(result))
    assert reply["requested"]["place"] == "kitchen"
    assert (reply["requested"]["x"], reply["requested"]["y"]) == (4.0, 1.5)
    assert position(server) == (4.0, 1.5)


def test_a_name_with_a_space_and_a_speed(policy: Path) -> None:
    server = build_server("mock://x", policy_file=policy)
    result = call(server, "move_to", place="dock 3", speed=0.2)
    assert not result["isError"], text(result)
    assert json.loads(text(result))["requested"]["speed"] == 0.2
    assert position(server) == (5.0, 1.0)


@pytest.mark.parametrize("name", ["dock 30", "pantry", "kitchen table"])
def test_an_unknown_place_is_refused_with_the_known_names(policy: Path, name: str) -> None:
    server = build_server("mock://x", policy_file=policy)
    result = call(server, "move_to", place=name)
    assert result["isError"]
    assert f"Unknown place {name!r}" in text(result)
    assert "The places it knows by name: kitchen, dock 3, stairs." in text(result)
    assert position(server) == (0.0, 0.0)


@pytest.mark.parametrize(
    "extra", [{"x": 1.0, "y": 1.0}, {"x": 1.0}, {"y": 1.0}],
)
def test_place_and_coordinates_together_are_refused(policy: Path, extra: dict) -> None:
    server = build_server("mock://x", policy_file=policy)
    result = call(server, "move_to", place="kitchen", **extra)
    assert result["isError"]
    assert "either place or x and y" in text(result)
    assert position(server) == (0.0, 0.0)


@pytest.mark.parametrize("bad", ["", "   ", 3, None])
def test_a_place_that_is_not_a_name_is_refused(policy: Path, bad) -> None:
    server = build_server("mock://x", policy_file=policy)
    result = call(server, "move_to", place=bad)
    assert result["isError"]
    assert position(server) == (0.0, 0.0)


def test_neither_place_nor_coordinates_is_refused(policy: Path) -> None:
    server = build_server("mock://x", policy_file=policy)
    result = call(server, "move_to")
    assert result["isError"]
    assert "Missing required argument 'x'" in text(result)


def test_coordinates_still_work_with_places(policy: Path) -> None:
    server = build_server("mock://x", policy_file=policy)
    assert not call(server, "move_to", x=1.0, y=2.0)["isError"]
    assert position(server) == (1.0, 2.0)


def test_a_place_in_a_no_go_zone_is_refused_like_coordinates(policy: Path) -> None:
    server = build_server("mock://x", policy_file=policy)
    by_name = call(server, "move_to", place="stairs")
    by_numbers = call(server, "move_to", x=8.5, y=8.5)
    assert by_name["isError"] and by_numbers["isError"]
    assert by_name["structuredContent"]["code"] == by_numbers["structuredContent"]["code"]
    assert position(server) == (0.0, 0.0)


def test_confirm_moves_shows_the_name_and_the_coordinates(policy: Path) -> None:
    server = build_server("mock://x", policy_file=policy, confirm_moves=True)
    prompt = server.toolbox.confirmation_prompt("move_to", {"place": "the kitchen"})
    assert prompt is not None
    assert prompt.startswith("Allow the robot to move to kitchen (x=4.0, y=1.5) at ")
    # Nothing to ask for a place the policy refuses anyway.
    assert server.toolbox.confirmation_prompt("move_to", {"place": "stairs"}) is None


def test_the_audit_log_shows_the_name_and_the_coordinates(
    policy: Path, tmp_path: Path
) -> None:
    log = tmp_path / "audit.jsonl"
    server = build_server("mock://x", policy_file=policy, audit_log=log)
    assert not call(server, "move_to", place="Kitchen")["isError"]
    lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [line["decision"] for line in lines] == ["started", "ran"]
    for line in lines:
        assert line["arguments"] == {"place": "Kitchen"}
        assert line["place"] == {"name": "kitchen", "x": 4.0, "y": 1.5}


def test_the_audit_log_of_a_plain_move_has_no_place(policy: Path, tmp_path: Path) -> None:
    log = tmp_path / "audit.jsonl"
    server = build_server("mock://x", policy_file=policy, audit_log=log)
    assert not call(server, "move_to", x=1.0, y=1.0)["isError"]
    for line in log.read_text(encoding="utf-8").splitlines():
        assert "place" not in json.loads(line)


def test_the_instructions_say_to_send_the_name(policy: Path) -> None:
    server = build_server("mock://x", policy_file=policy)
    places = server.toolbox.places_text()
    assert "call move_to with place set to its name" in places
