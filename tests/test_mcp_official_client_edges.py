"""
``apyrobo mcp`` edge paths against the official MCP Python SDK client.

tests/test_mcp_official_client.py covers the happy paths (a move, a clamp, a
no-go refusal, the safety report). This module covers what a client sees
when things go wrong or are only planned: a plan that cannot proceed, a bad
argument, an unknown tool, and the tool titles a client shows its user.
Checked in both protocol eras with the client installed by the ``dev``
extra (mcp 2.3 and 2.4 both pass). Skipped when ``mcp`` is not installed.
"""
from __future__ import annotations

import json
import sys
from importlib.metadata import version

import pytest

pytest.importorskip("mcp")
if int(version("mcp").split(".")[0]) < 2:
    pytest.skip("needs mcp>=2.2 (2026-07-28 client)", allow_module_level=True)

import anyio  # noqa: E402  (installed with mcp)
from mcp import ClientSession  # noqa: E402
from mcp.client.stdio import StdioServerParameters, stdio_client  # noqa: E402

SERVER = StdioServerParameters(
    command=sys.executable,
    args=["-m", "apyrobo", "mcp", "--max-speed", "0.5", "--no-go", "2,2,4,4"],
)
TIMEOUT_S = 60


async def _exercise(session: ClientSession) -> dict:
    tools = await session.list_tools()
    plan = await session.call_tool("plan_task", {"task": "go to 3,3"})
    bad_arg = await session.call_tool("move_to", {"x": "abc", "y": 0.0})
    missing = await session.call_tool("rotate", {})
    try:
        await session.call_tool("no_such_tool", {})
        unknown = None
    except Exception as exc:  # the SDK raises on a JSON-RPC error
        unknown = exc
    status = await session.call_tool("robot_status", {})
    return {
        "tools": {t.name: t for t in tools.tools},
        "plan": plan,
        "bad_arg": bad_arg,
        "missing": missing,
        "unknown": unknown,
        "status": status,
    }


def _run(era: str) -> dict:
    async def main() -> dict:
        with anyio.fail_after(TIMEOUT_S):
            async with (
                stdio_client(SERVER) as (read, write),
                ClientSession(read, write) as session,
            ):
                if era == "handshake":
                    await session.initialize()
                else:
                    await session.discover()
                return await _exercise(session)

    return anyio.run(main)


@pytest.fixture(scope="module", params=["handshake", "stateless"])
def out(request):
    return _run(request.param)


def test_every_tool_has_a_title_the_client_can_show(out):
    for name, tool in out["tools"].items():
        assert tool.title, f"{name} has no title"
        assert tool.annotations is not None and tool.annotations.title == tool.title


def test_motion_tools_are_marked_destructive_and_readers_read_only(out):
    tools = out["tools"]
    for name in ("move_to", "rotate", "execute_task"):
        assert tools[name].annotations.destructive_hint is True, name
    for name in ("robot_status", "list_capabilities", "plan_task", "safety_report"):
        assert tools[name].annotations.read_only_hint is True, name


def test_plan_into_a_no_go_zone_says_it_cannot_proceed(out):
    plan = out["plan"]
    assert not plan.is_error  # planning succeeded; the plan itself is refused
    body = json.loads(plan.content[0].text)
    assert body["can_proceed"] is False
    assert body["reason"].startswith("REFUSED by safety policy")
    assert "collision zone" in body["reason"]


def test_bad_argument_is_a_readable_tool_error(out):
    bad = out["bad_arg"]
    assert bad.is_error
    assert bad.content[0].text == "Argument 'x' must be a number, got 'abc'."


def test_missing_argument_is_a_readable_tool_error(out):
    missing = out["missing"]
    assert missing.is_error
    assert missing.content[0].text == "Missing required argument 'angle_rad'."


def test_unknown_tool_is_a_protocol_error_naming_the_tool(out):
    assert out["unknown"] is not None
    assert "Unknown tool: 'no_such_tool'" in str(out["unknown"])


def test_server_keeps_answering_after_the_errors(out):
    status = out["status"]
    assert not status.is_error
    assert json.loads(status.content[0].text)["robot_id"] == "turtlebot4"
