"""docs/mcp.md "What the agent can learn about the robot" stays true.

The section is a map onto other sections, so every link in it must land on a
heading of docs/mcp.md, and the facts it states in its own words (which tools
are read-only, the fixed tool list, the refusal codes, the flags) are checked
against the server here.
"""
from __future__ import annotations

import re
from pathlib import Path

from apyrobo.mcp_server import build_server

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "mcp.md"
HEADING = "## What the agent can learn about the robot"


def _doc() -> str:
    return DOC.read_text(encoding="utf-8")


def _section() -> str:
    doc = _doc()
    assert HEADING in doc
    return doc.split(HEADING, 1)[1].split("\n## ", 1)[0]


def _slug(heading: str) -> str:
    # GitHub's anchor rule: lower case, drop punctuation except - and _,
    # spaces become hyphens.
    text = heading.strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def _anchors() -> set[str]:
    in_code = False
    anchors = set()
    for line in _doc().splitlines():
        if line.startswith("```"):
            in_code = not in_code
            continue
        if not in_code and line.startswith("#"):
            anchors.add(_slug(line.lstrip("#")))
    return anchors


def _tools() -> dict:
    server = build_server(max_speed=0.5)
    resp = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    return {t["name"]: t for t in resp["result"]["tools"]}


def test_section_sits_before_options():
    doc = _doc()
    assert doc.index(HEADING) < doc.index("\n## Options\n")


def test_every_link_lands_on_a_heading():
    links = re.findall(r"\]\(#([^)]+)\)", _section())
    assert len(links) >= 5
    anchors = _anchors()
    missing = [link for link in links if link not in anchors]
    assert not missing, missing


def test_read_only_split_matches_the_tool_annotations():
    section = _section()
    tools = _tools()
    read_only = sorted(n for n, t in tools.items() if t["annotations"]["readOnlyHint"])
    moves = sorted(
        n for n, t in tools.items()
        if not t["annotations"]["readOnlyHint"] and t["annotations"]["destructiveHint"]
    )
    assert read_only == sorted(["robot_status", "list_capabilities", "plan_task", "safety_report"])
    assert moves == sorted(["move_to", "rotate", "execute_task"])
    assert tools["stop"]["annotations"]["destructiveHint"] is False
    row = next(line for line in section.splitlines() if line.startswith("| What may I call?"))
    for name in read_only + moves + ["stop"]:
        assert f"`{name}`" in row, name


def test_tool_list_is_fixed():
    server = build_server(max_speed=0.5)
    resp = server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {}},
    })
    assert resp["result"]["capabilities"]["tools"]["listChanged"] is False
    assert "`listChanged` is false" in _section()


def test_codes_named_are_in_the_refusal_table():
    doc = _doc()
    table = doc.split("## Refusal codes", 1)[1].split("\n## ", 1)[0]
    row = next(line for line in _section().splitlines() if line.startswith("| What happened?"))
    for code in ("collision_zone", "outside_allowed_area", "battery_below_minimum"):
        assert f"`{code}`" in row
        assert f"| `{code}` |" in table, code


def test_flags_named_are_in_the_options_table():
    doc = _doc()
    options = doc.split("\n## Options\n", 1)[1].split("\n### ", 1)[0]
    for flag in re.findall(r"`(--[a-z-]+)", _section()):
        assert f"| `{flag}" in options, flag
