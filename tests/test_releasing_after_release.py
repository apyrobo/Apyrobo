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


# Sentences that tell the reader the release is not out yet. Spaces match any
# run of whitespace (and a blockquote's ">"), so a sentence wrapped over two
# lines still counts.
_CAVEATS = [
    r"(?:last|latest) (?:PyPI )?release \(4\.0\.0\)",
    r"PyPI release \(4\.0\.0\)",
    r"that release \(4\.0\.0\)",
    r"newer than the (?:latest PyPI release|4\.0\.0 release)",
    r"not in (?:a )?PyPI",
    r"[Uu]ntil (?:a newer|the next) release",
    r"is in a PyPI release",
    r"gives 4\.0\.0",
    r"PyPI 4\.0\.0 has no",
    r"not yet in a PyPI release",
    r"after the next release",
    r"[Tt]he next PyPI release",
    r"[Uu]ntil a release with",
]
CAVEAT = re.compile("|".join(p.replace(" ", r"[\s>]+") for p in _CAVEATS))
CAVEAT_HEADING = "### Sentences that say the release is not out"


def _caveat_list() -> set[tuple[str, str]]:
    step = _step6()
    assert CAVEAT_HEADING in step, "docs/RELEASING.md step 6 has no caveat list"
    section = step.split(CAVEAT_HEADING, 1)[1]
    return set(re.findall(r'^- `([^`]+)` under "(.+?)":', section, flags=re.M))


def _heading_above(text: str, offset: int) -> str:
    heading, fenced = "", False
    for line in text[:offset].splitlines():
        if line.startswith("```"):
            fenced = not fenced
        elif line.startswith("#") and not fenced:
            heading = line.strip()
    return heading


def _caveats_in_repo() -> set[tuple[str, str]]:
    pages = [ROOT / "README.md", ROOT / "ROADMAP.md", ROOT / "llms.txt"]
    pages += (ROOT / "docs").rglob("*.md")
    pages += (ROOT / "demos").rglob("*.md")
    pages += (ROOT / "packaging").rglob("*.md")
    found = set()
    for page in pages:
        if page == RELEASING or not page.is_file():
            continue
        text = page.read_text(encoding="utf-8")
        for match in CAVEAT.finditer(text):
            found.add((page.relative_to(ROOT).as_posix(), _heading_above(text, match.start())))
    return found


def test_every_not_released_sentence_is_on_the_caveat_list():
    missing = sorted(_caveats_in_repo() - _caveat_list())
    assert not missing, f"add to docs/RELEASING.md step 6 caveat list: {missing}"


def test_every_caveat_list_entry_points_at_a_real_heading():
    stale = []
    for page, heading in sorted(_caveat_list()):
        path = ROOT / page
        lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
        if heading not in (line.strip() for line in lines):
            stale.append((page, heading))
    assert not stale, f"caveat list names a page or heading that is gone: {stale}"


def test_caveat_pattern_catches_a_wrapped_sentence():
    text = "> **Availability:** newer than the latest PyPI\n> release (4.0.0)."
    assert CAVEAT.search(text)
    assert not CAVEAT.search("whose `4.0.0` release delivered the v4-v7 milestones")


def test_caveat_pattern_catches_the_roadmap_and_bundle_wording():
    for text in (
        "On `main`, not yet in a PyPI release",
        "`uvx apyrobo mcp` after the next release",
        "- The next PyPI release, so `uvx apyrobo mcp` works",
        "Until a release with `apyrobo mcp` is on PyPI it is\n  pinned",
    ):
        assert CAVEAT.search(text), text
