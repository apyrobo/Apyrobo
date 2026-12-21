"""Every Agent provider a page names is one Agent() accepts.

llms.txt's Quick start said ``Agent(provider="rule")  # or "openai",
"anthropic", etc.`` and demos/orchestration_flow/README.md said to swap to
``Agent(provider="anthropic")``. Both raise ``ValueError: Unknown provider``:
the providers are rule, llm, tool_calling, multi_turn, auto and routed, and a
model is chosen with ``model=``. This scans the pages people and coding agents
read for provider names, including the alternatives a comment offers.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from apyrobo.skills.agent import Agent

ROOT = Path(__file__).resolve().parent.parent

# provider="x" but not llm_provider="x" or --provider.
_PROVIDER = re.compile(r'(?<![\w-])provider="([^"]+)"')
# The alternatives a comment offers after an Agent(provider=...) call:
#   Agent(provider="rule")  # or "openai", "anthropic", etc.
_COMMENT_ALTERNATIVES = re.compile(r'Agent\(provider=[^#\n]*#\s*or\s+([^\n]*)')


def _pages() -> list[Path]:
    pages = [
        ROOT / "README.md",
        ROOT / "llms.txt",
        *sorted((ROOT / "docs").rglob("*.md")),
        *sorted((ROOT / "demos").rglob("*.md")),
        *sorted((ROOT / "demos").rglob("*.py")),
        *sorted((ROOT / "examples").glob("*.py")),
    ]
    return [p for p in pages if p.is_file()]


def _names(text: str) -> set[str]:
    names = set(_PROVIDER.findall(text))
    for alternatives in _COMMENT_ALTERNATIVES.findall(text):
        names.update(re.findall(r'"([^"]+)"', alternatives))
    return names


def _accepted(name: str) -> bool:
    try:
        Agent(provider=name)
    except ValueError as exc:
        return "Unknown provider" not in str(exc)
    except Exception:
        # Known provider that needs more than a name (routed needs a router).
        return True
    return True


def test_the_scan_sees_the_lines_this_was_found_on():
    assert _names('agent = Agent(provider="rule")  # or "openai", "anthropic", etc.') == {
        "rule", "openai", "anthropic",
    }
    assert _names('profile.llm_provider="anthropic"') == set()
    assert not _accepted("anthropic")
    assert not _accepted("openai")
    for name in ("rule", "llm", "tool_calling", "multi_turn", "auto", "routed"):
        assert _accepted(name), name


@pytest.mark.parametrize("path", _pages(), ids=lambda p: p.relative_to(ROOT).as_posix())
def test_page_names_only_providers_agent_accepts(path: Path):
    names = _names(path.read_text(encoding="utf-8"))
    unknown = sorted(n for n in names if not _accepted(n))
    assert not unknown, (
        f"{path.relative_to(ROOT)} names Agent provider(s) {unknown}, which "
        "Agent() refuses; use provider=\"llm\" with model=... instead"
    )


def test_llms_txt_lists_every_mcp_tool_and_the_place_argument():
    from apyrobo.core.robot import Robot
    from apyrobo.mcp_server import RobotToolbox
    from apyrobo.safety.enforcer import SafetyEnforcer

    robot = Robot.discover("mock://llms-txt-check")
    toolbox = RobotToolbox(
        robot, SafetyEnforcer(robot), Agent(provider="rule"), "mock://llms-txt-check"
    )
    tools = [spec["name"] for spec in toolbox.list_tools()]
    assert len(tools) == 8, tools
    text = (ROOT / "llms.txt").read_text(encoding="utf-8")
    for tool in tools:
        assert f"`{tool}`" in text, tool
    assert "`place`" in text
    assert "docs/mcp.md#name-the-places" in text
