"""docs/RELEASING.md step 6 lists every page that installs from GitHub.

Until a release with ``apyrobo mcp`` is on PyPI, some pages install from
``git+https://github.com/apyrobo/Apyrobo``. Step 6 is the checklist for switching
them back after the release; a page missing from it would keep sending new users
to unreleased main.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RELEASING = ROOT / "docs" / "RELEASING.md"
GIT_FORM = "git+https://github.com/apyrobo/Apyrobo"
STEP_HEADING = "## 6. After PyPI shows the release: switch installs back"


def _step6() -> str:
    text = RELEASING.read_text(encoding="utf-8")
    assert STEP_HEADING in text, "docs/RELEASING.md has no after-release step"
    section = text.split(STEP_HEADING, 1)[1]
    return re.split(r"^## ", section, maxsplit=1, flags=re.M)[0]


def _listed() -> set[str]:
    return set(re.findall(r"^- `([^`]+)`\s*$", _step6(), flags=re.M))


def _pages_with_git_form() -> set[str]:
    pages = [ROOT / "README.md", ROOT / "ROADMAP.md", ROOT / "llms.txt"]
    pages += (ROOT / "docs").rglob("*.md")
    pages += (ROOT / "demos").rglob("*.md")
    # The Claude Desktop bundle pins apyrobo in its own pyproject.toml.
    pages += (ROOT / "packaging").rglob("*")
    return {
        p.relative_to(ROOT).as_posix()
        for p in pages
        if p.is_file()
        and p != RELEASING
        and p.suffix in {".md", ".toml", ".json", ".txt", ".py"}
        and GIT_FORM in p.read_text(encoding="utf-8")
    }


def test_every_page_with_the_git_install_is_listed():
    missing = sorted(_pages_with_git_form() - _listed())
    assert not missing, f"add to docs/RELEASING.md step 6: {missing}"


def test_every_listed_page_exists():
    gone = sorted(p for p in _listed() if not (ROOT / p).is_file())
    assert not gone, f"listed in docs/RELEASING.md step 6 but not in the repo: {gone}"


def test_step6_names_the_guard_test_and_mcp_config():
    step = _step6()
    assert "tests/test_docs_install_guard.py" in step
    assert "FIRST_PYPI_MCP_RELEASE" in step


def test_step6_says_how_to_build_the_claude_desktop_bundle():
    step = _step6()
    assert "packaging/mcpb/pyproject.toml" in step
    assert '"apyrobo>=4.2"' in step
    assert "npx @anthropic-ai/mcpb pack packaging/mcpb" in step
    assert "GitHub Release" in step
