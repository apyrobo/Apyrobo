"""A guide's LLM example names the API key it needs.

docs/quickstart_5min.md showed ``Agent(provider="llm", model="claude-sonnet-5-5")``
under a bare "With Anthropic" comment, and the README and the video script did
the same for their examples. With no key the agent warns and plans with the
rule planner, so a newcomer who never set ANTHROPIC_API_KEY sees the rule
planner's result and no model. Each page that shows an LLM model in a code
block now names the variable that model reads.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from apyrobo.core.robot import Robot
from apyrobo.skills.agent import Agent, AgentProvider

ROOT = Path(__file__).resolve().parent.parent

_LLM_MODEL = re.compile(r'provider="llm",\s*model="([^"]+)"')
_KEY_FOR_PREFIX = {
    "claude-": "ANTHROPIC_API_KEY",
    "anthropic/": "ANTHROPIC_API_KEY",
    "gpt-": "OPENAI_API_KEY",
    "openai/": "OPENAI_API_KEY",
}


def _pages() -> list[Path]:
    pages = [
        ROOT / "README.md",
        ROOT / "llms.txt",
        *sorted((ROOT / "docs").rglob("*.md")),
        *sorted((ROOT / "demos").rglob("*.md")),
        *sorted((ROOT / "examples").glob("*.py")),
    ]
    return [p for p in pages if _LLM_MODEL.search(p.read_text(encoding="utf-8"))]


def _keys_needed(text: str) -> set[str]:
    keys = set()
    for model in _LLM_MODEL.findall(text):
        for prefix, key in _KEY_FOR_PREFIX.items():
            if model.startswith(prefix):
                keys.add(key)
    return keys


def test_the_pages_this_was_found_on_are_checked():
    names = {p.relative_to(ROOT).as_posix() for p in _pages()}
    assert {"README.md", "docs/quickstart_5min.md", "docs/video_tutorial.md"} <= names
    assert "examples/01_hello_robot.py" in names
    assert {"llms.txt", "demos/orchestration_flow/README.md"} <= names


@pytest.mark.parametrize("path", _pages(), ids=lambda p: p.relative_to(ROOT).as_posix())
def test_page_names_the_key_its_llm_example_reads(path: Path):
    text = path.read_text(encoding="utf-8")
    missing = sorted(k for k in _keys_needed(text) if k not in text)
    assert not missing, (
        f"{path.name} shows an LLM example but never names {', '.join(missing)}"
    )


def test_quickstart_quotes_the_warning_the_agent_prints(caplog, capsys):
    page = (ROOT / "docs" / "quickstart_5min.md").read_text(encoding="utf-8")
    assert "LLM provider failed (...)" in page

    class _Failing(AgentProvider):
        def plan(self, task, available_skills, capabilities, **kwargs):
            raise RuntimeError("AuthenticationError: invalid x-api-key")

    agent = Agent(provider="rule")
    agent._provider = _Failing()
    robot = Robot.discover("mock://turtlebot4")
    with caplog.at_level("WARNING"):
        done = agent.execute("pick up the object at (5, 3)", robot)
    out = caplog.text + capsys.readouterr().err
    assert "LLM provider failed (" in out
    assert done.status.value == "completed"

    refused = agent.execute("patrol the warehouse", robot)
    assert refused.status.value == "failed"
    assert "invalid x-api-key" in str(refused.error)
