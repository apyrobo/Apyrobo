"""The docs say what the safety enforcer covers, and what it does not.

README.md and docs/comparison.md used to say that agents cannot bypass it. An
agent with a shell can: it never goes through APYROBO (docs/mcp.md, "If your
agent also has a shell").
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from apyrobo.mcp_server import build_server

ROOT = Path(__file__).resolve().parent.parent
SHELL_HEADING = "### If your agent also has a shell"
SHELL_LINK = "mcp.md#if-your-agent-also-has-a-shell"
PAGES = [
    ROOT / "README.md",
    ROOT / "llms.txt",
    ROOT / "ROADMAP.md",
    *sorted((ROOT / "docs").rglob("*.md")),
    *sorted((ROOT / "apyrobo" / "safety").glob("*.py")),
]
CANNOT_BYPASS = re.compile(
    r"(can't|cannot|can not|can never|no agent[^.]{0,40}can) (be )?(bypass|circumvent)",
    re.IGNORECASE,
)


@pytest.mark.parametrize(
    "page",
    [
        "README.md",
        "docs/comparison.md",
        "docs/architecture.md",
        "docs/concepts/nl_safety_policies.md",
    ],
)
def test_pages_that_claim_enforcement_link_to_its_limit(page):
    assert SHELL_LINK in (ROOT / page).read_text(encoding="utf-8")


def test_the_linked_section_exists():
    assert SHELL_HEADING in (ROOT / "docs" / "mcp.md").read_text(encoding="utf-8").splitlines()


def test_no_page_says_the_enforcer_cannot_be_bypassed():
    found = [
        f"{page.relative_to(ROOT)}: {match.group(0)}"
        for page in PAGES
        for match in CANNOT_BYPASS.finditer(" ".join(page.read_text(encoding="utf-8").split()))
    ]
    assert not found, found


def test_the_model_gets_no_tool_to_change_the_limits():
    """README.md and docs/comparison.md say so. A new tool has to be weighed against it."""
    tools = {tool["name"] for tool in build_server("mock://turtlebot4").toolbox.list_tools()}
    assert tools == {
        "robot_status",
        "list_capabilities",
        "plan_task",
        "safety_report",
        "move_to",
        "rotate",
        "execute_task",
        "stop",
    }
