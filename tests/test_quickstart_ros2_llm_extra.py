"""A guide that plans with an LLM must install the ``llm`` extra.

docs/QUICKSTART.md "Install next to ROS 2" is followed by a Python example
that uses ``Agent(provider="llm", ...)``. Installed without ``[llm]`` there is
no litellm, so the agent warns and quietly plans with the rule planner.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

_PIP_FROM_GIT = re.compile(r"^pip install .*git\+https://github\.com/apyrobo/Apyrobo.*$", re.M)


def _pages_using_llm_after_git_install() -> list[Path]:
    pages = []
    for path in sorted((ROOT / "docs").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        if 'provider="llm"' in text and _PIP_FROM_GIT.search(text):
            pages.append(path)
    return pages


def test_quickstart_is_covered():
    names = [p.name for p in _pages_using_llm_after_git_install()]
    assert "QUICKSTART.md" in names


@pytest.mark.parametrize(
    "path", _pages_using_llm_after_git_install(), ids=lambda p: p.name
)
def test_git_install_includes_llm_extra(path: Path):
    text = path.read_text(encoding="utf-8")
    for line in _PIP_FROM_GIT.findall(text):
        assert re.search(r"apyrobo\[[^\]]*\bllm\b", line), (
            f"{path.name}: {line!r} lacks the llm extra, but the page plans "
            'with Agent(provider="llm")'
        )


def test_quickstart_says_what_happens_without_it():
    text = (ROOT / "docs/QUICKSTART.md").read_text(encoding="utf-8")
    section = text.split("### Install next to ROS 2", 1)[1].split("### Connect from Python", 1)[0]
    assert "ANTHROPIC_API_KEY" in section
    assert "rule planner" in section
