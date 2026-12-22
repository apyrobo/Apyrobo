"""The "If you also run mcp-ros2" section of docs/mcp.md.

mcp-ros2 parses its options only in the ``--name=value`` form, and its
acting tools can reach every Nav2 action that moves a base, so the section
must show the ``=`` form, deny more than ``navigate_to_pose``, and say which
of its two modes is the safer one.
"""

from __future__ import annotations

import re
from pathlib import Path

DOC = Path(__file__).resolve().parents[1] / "docs" / "mcp.md"
HEADING = "### If you also run mcp-ros2"


def _section() -> str:
    text = DOC.read_text(encoding="utf-8")
    assert HEADING in text
    body = text.split(HEADING, 1)[1]
    return re.split(r"\n#{2,3} ", body, maxsplit=1)[0]


def test_find_what_you_need_links_the_section() -> None:
    text = DOC.read_text(encoding="utf-8")
    table = text.split("## Find what you need", 1)[1].split("\n## ", 1)[0]
    assert "(#if-you-also-run-mcp-ros2)" in table


def test_section_names_the_version_and_commit_it_was_read_at() -> None:
    section = _section()
    assert "https://github.com/yurirocha15/mcp-ros2" in section
    assert "0.1.1" in section
    assert re.search(r"\b[0-9a-f]{7}\b", section)


def test_deny_flags_use_the_equals_form_and_cover_nav2_motion() -> None:
    section = _section()
    denied = re.findall(r"--deny=(\S+)", section)
    for name in ("/cmd_vel", "/navigate_to_pose", "/navigate_through_poses", "/follow_waypoints"):
        assert name in denied, name
    # mcp-ros2 rejects "--deny /cmd_vel" (space form); none may be shown.
    assert not re.search(r"--(deny|allow) /", section)


def test_read_only_is_shown_and_called_the_safer_mode() -> None:
    section = _section()
    assert "ros2 run mcp_ros2 mcp_ros2 --read-only" in section
    assert "`--read-only` is the safer" in section


def test_section_does_not_claim_confirm_is_a_limit() -> None:
    section = _section()
    assert "`--confirm`" in section
    assert "not a speed or zone" in section
