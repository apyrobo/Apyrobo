"""--confirm-moves when the route cannot be checked.

With no-go zones set, the question for a move_to is only asked once the
route to the target has been checked. If that check cannot be made (the
position or the planner could not be read for a moment), the move must be
refused there and then, with the reason. It must never skip the question and
then run unasked because the next read happens to work.
"""

from __future__ import annotations

import io
import json

import pytest

from apyrobo.mcp_server import build_server

ZONE = {"x_min": 10.0, "y_min": 10.0, "x_max": 11.0, "y_max": 11.0}
ELICIT = {"elicitation": {"form": {}}}
MODERN_META = {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientCapabilities": ELICIT,
}


def _fail_first_position_read(server):
    robot = server.toolbox.enforcer._robot
    real = robot.get_position
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("odometry not in yet")
        return real()

    robot.get_position = flaky


@pytest.fixture
def server():
    srv = build_server("mock://tb", no_go_zones=[ZONE], confirm_moves=True)
    _fail_first_position_read(srv)
    return srv


def _moves_sent(server):
    return server.toolbox.enforcer.moves_sent


def test_modern_call_is_refused_not_run_unasked(server):
    resp = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                          "params": {"name": "move_to", "arguments": {"x": 2.0, "y": 0.0},
                                     "_meta": MODERN_META}})
    result = resp["result"]
    assert result.get("resultType") == "complete"
    assert result["isError"] is True
    text = result["content"][0]["text"]
    assert "REFUSED" in text
    assert "Cannot check the route" in text
    assert result["structuredContent"]["code"] == "path_unchecked"
    assert _moves_sent(server) == 0


def test_legacy_call_is_refused_not_run_unasked(server):
    messages = [
        {"jsonrpc": "2.0", "id": 0, "method": "initialize",
         "params": {"protocolVersion": "2025-11-25", "capabilities": ELICIT}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
         "params": {"name": "move_to", "arguments": {"x": 2.0, "y": 0.0}}},
    ]
    stdin = io.StringIO("".join(json.dumps(m) + "\n" for m in messages))
    stdout = io.StringIO()
    server.serve(stdin, stdout)
    lines = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert all(m.get("method") != "elicitation/create" for m in lines)
    reply = next(m for m in lines if m.get("id") == 1)
    assert reply["result"]["isError"] is True
    assert "Cannot check the route" in reply["result"]["content"][0]["text"]
    assert server.toolbox.enforcer.get_position() == pytest.approx((0.0, 0.0))


def test_a_refused_route_check_does_not_leak_into_the_next_move(server):
    first = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                           "params": {"name": "move_to", "arguments": {"x": 2.0, "y": 0.0},
                                      "_meta": MODERN_META}})
    assert first["result"]["isError"] is True
    # The position reads fine now: the next move gets its question as usual.
    second = server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                            "params": {"name": "move_to", "arguments": {"x": 2.0, "y": 0.0},
                                       "_meta": MODERN_META}})
    assert second["result"]["resultType"] == "input_required"
