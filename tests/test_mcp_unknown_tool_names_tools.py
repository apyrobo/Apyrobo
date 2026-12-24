"""A tools/call with a missing or unknown tool name says which tools exist."""
from __future__ import annotations

import pytest

from apyrobo.mcp_server import INVALID_PARAMS, build_server


def initialize():
    return {
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "t", "version": "0"}},
    }


def call(params):
    return {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": params}


@pytest.fixture
def server(tmp_path):
    server = build_server(audit_log=tmp_path / "audit.jsonl")
    server.handle(initialize())
    return server


def tool_names(server):
    reply = server.handle({"jsonrpc": "2.0", "id": 9, "method": "tools/list", "params": {}})
    return sorted(tool["name"] for tool in reply["result"]["tools"])


def error(reply):
    assert "result" not in reply
    assert reply["error"]["code"] == INVALID_PARAMS
    return reply["error"]["message"]


def test_missing_name_says_it_is_missing_not_unknown_none(server):
    message = error(server.handle(call({"arguments": {}})))
    assert message.startswith("Missing tool name: tools/call needs params.name")
    assert "None" not in message
    assert ", ".join(tool_names(server)) in message


@pytest.mark.parametrize("name", ["", "   "])
def test_blank_name_counts_as_missing(server, name):
    message = error(server.handle(call({"name": name, "arguments": {}})))
    assert message.startswith("Missing tool name")


@pytest.mark.parametrize("name", [3, ["move_to"], True])
def test_non_string_name_is_named(server, name):
    message = error(server.handle(call({"name": name, "arguments": {}})))
    assert message.startswith(f"Tool name must be a string, got {name!r}")
    assert "move_to" in message


def test_unknown_name_keeps_its_prefix_and_lists_the_tools(server):
    message = error(server.handle(call({"name": "no_such_tool", "arguments": {}})))
    assert message.startswith("Unknown tool: 'no_such_tool'")
    assert message.endswith("this server has: " + ", ".join(tool_names(server)))


def test_close_name_gets_a_suggestion(server):
    message = error(server.handle(call({"name": "move", "arguments": {"x": 1, "y": 1}})))
    assert "(did you mean 'move_to'?)" in message


def test_unknown_tool_does_not_move_the_robot(server):
    before = server.toolbox._position()
    server.handle(call({"name": "moveto", "arguments": {"x": 1.0, "y": 1.0}}))
    assert server.toolbox._position() == before


def test_known_tool_still_runs(server):
    reply = server.handle(call({"name": "robot_status", "arguments": {}}))
    assert reply["result"].get("isError") is not True
