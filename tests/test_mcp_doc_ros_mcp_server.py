"""The "If you also run ROS-MCP Server" section of docs/mcp.md.

ROS-MCP Server's README and installation guide (ros-mcp 3.1.2) document no
read-only mode, allow-list or speed limit, so the section must say so plainly,
name the version it was read at, and tell a base user to give the agent one
of the two servers for motion, not both.
"""

from __future__ import annotations

import re
from pathlib import Path

DOC = Path(__file__).resolve().parents[1] / "docs" / "mcp.md"
HEADING = "### If you also run ROS-MCP Server"


def _section() -> str:
    text = DOC.read_text(encoding="utf-8")
    assert HEADING in text
    body = text.split(HEADING, 1)[1]
    return re.split(r"\n#{2,3} ", body, maxsplit=1)[0]


def test_find_what_you_need_links_the_section() -> None:
    text = DOC.read_text(encoding="utf-8")
    table = text.split("## Find what you need", 1)[1].split("\n## ", 1)[0]
    assert "(#if-you-also-run-ros-mcp-server)" in table


def test_section_sits_next_to_the_mcp_ros2_one() -> None:
    text = DOC.read_text(encoding="utf-8")
    ros2 = text.index("### If you also run mcp-ros2")
    ros_mcp = text.index(HEADING)
    shell = text.index("### If your agent also has a shell")
    assert ros2 < ros_mcp < shell


def test_section_names_the_project_version_and_date_read() -> None:
    section = " ".join(_section().split())
    assert "https://github.com/robotmcp/ros-mcp-server" in section
    assert "3.1.2" in section
    assert "24 December 2026" in section


def test_section_says_plainly_there_is_no_option_to_drop_motion_tools() -> None:
    section = " ".join(_section().split())
    assert "Neither page documents a way to start it without" in section
    assert "nor a speed or topic limit" in section
    # No flag is invented for it: the only command shown is its own install line.
    assert "--read-only" not in section
    assert "--deny" not in section


def test_section_says_one_of_the_two_for_motion() -> None:
    section = " ".join(_section().split())
    assert "one of the two for motion, not both" in section


def test_section_makes_no_safer_claim() -> None:
    section = _section().lower()
    assert "safer" not in section
