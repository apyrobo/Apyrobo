"""The newest Highlights block stays short and its links keep working."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CHANGELOG = ROOT / "CHANGELOG.md"
LINK = re.compile(r"\]\(([^)#\s]+)#([^)\s]+)\)")


def _highlights() -> str:
    """The newest Highlights block: [Unreleased], or the latest release.

    scripts/bump_version.sh moves the block from [Unreleased] into the new
    version's section, and these tests have to pass on that commit too.
    """
    sections = CHANGELOG.read_text(encoding="utf-8").split("\n## [")[1:3]
    assert sections[0].startswith("Unreleased]")
    found = [s for s in sections if "\n### Highlights" in s]
    assert found, "neither [Unreleased] nor the latest release has a Highlights block"
    newest = found[0]
    assert newest.index("### Highlights") < newest.index("### Added")
    return newest.split("### Highlights", 1)[1].split("\n### ", 1)[0]


def _bullets(block: str) -> list[str]:
    return [b.strip() for b in re.split(r"\n(?=- )", block) if b.strip().startswith("- ")]


def _slug(heading: str) -> str:
    """GitHub's anchor for a markdown heading."""
    s = heading.strip().lower()
    s = re.sub(r"[^\w\- ]", "", s)
    return s.replace(" ", "-")


def _anchors(path: Path) -> set[str]:
    out: set[str] = set()
    in_code = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            in_code = not in_code
            continue
        if not in_code and line.startswith("#"):
            out.add(_slug(line.lstrip("#")))
    return out


def test_highlights_are_at_most_ten_bullets():
    bullets = _bullets(_highlights())
    assert 1 <= len(bullets) <= 10, f"{len(bullets)} Highlights bullets"


def test_every_mcp_highlight_links_a_real_docs_section():
    for bullet in _bullets(_highlights()):
        if bullet.startswith("- Behaviour changes"):
            continue
        links = LINK.findall(bullet)
        assert links, f"no docs link in: {bullet[:60]}"
        for target, anchor in links:
            path = ROOT / target
            assert path.is_file(), f"{target} does not exist"
            assert anchor in _anchors(path), f"{target}#{anchor} has no heading"


NUMBERS = {"seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}


def test_client_count_matches_mcp_config():
    from apyrobo.mcp_clients import CLIENTS

    bullet = next(b for b in _bullets(_highlights()) if "mcp config" in b)
    m = re.search(r"for (\w+) clients", bullet)
    assert m, "the mcp config highlight no longer says how many clients"
    assert NUMBERS[m.group(1)] == len(CLIENTS)


@pytest.mark.parametrize(
    "feature, caveat, link",
    [
        ("polygons", "In a policy file", "docs/mcp.md#options"),
        (
            "--check-zones-during-move",
            "not sensors",
            "docs/mcp.md#check-the-drive-not-only-the-plan",
        ),
        ("apyrobo mcp audit verify", "It has no key", "docs/mcp.md#check-the-log"),
        ("name places", "an unknown name is refused", "docs/mcp.md#name-the-places"),
        ("apyrobo dashboard --audit-log PATH", "newest", "docs/mcp.md#keep-an-audit-log"),
        ("one-click bundle", "build from the repo", "packaging/mcpb/README.md#build-and-check"),
        ('move_to(place="kitchen")', "drives to a named place", "docs/mcp.md#name-the-places"),
    ],
)
def test_newest_safety_features_are_listed_with_their_limits(feature, caveat, link):
    [bullet] = [b for b in _bullets(_highlights()) if feature in " ".join(b.split())]
    text = " ".join(bullet.split())
    assert caveat in text
    assert f"]({link})" in text


def test_llm_planning_highlight_names_the_current_defaults_and_links_its_docs():
    from apyrobo.llm_models import DEFAULT_ANTHROPIC_MODEL, DEFAULT_OPENAI_MODEL

    [bullet] = [b for b in _bullets(_highlights()) if "Planning with an LLM" in b]
    text = " ".join(bullet.split())
    assert "works with current Claude and GPT models" in text
    assert f"`{DEFAULT_ANTHROPIC_MODEL}`" in text
    assert f"`{DEFAULT_OPENAI_MODEL}`" in text
    [(target, anchor)] = [
        (t, a) for t, a in LINK.findall(bullet) if t == "docs/quickstart_5min.md"
    ]
    assert anchor in _anchors(ROOT / target), f"{target}#{anchor} has no heading"


def test_drive_time_highlight_matches_the_default_interval():
    from apyrobo.safety.enforcer import SafetyPolicy

    policy = SafetyPolicy()
    assert policy.check_zones_during_move is False
    [bullet] = [b for b in _bullets(_highlights()) if "--check-zones-during-move" in b]
    text = " ".join(bullet.split())
    assert f"every {policy.watchdog_interval:g} s unless `--watchdog-interval`" in text
    assert "off by default" in text


@pytest.mark.skipif(not (shutil.which("bash") and shutil.which("awk")), reason="needs bash and awk")
def test_releasing_command_prints_the_highlights_with_absolute_links():
    """docs/RELEASING.md step 3: the block to paste on the GitHub Release page."""
    step = (ROOT / "docs" / "RELEASING.md").read_text(encoding="utf-8")
    step = step.split("## 3. Tag", 1)[1].split("\n## ", 1)[0]
    [command] = [c for c in re.findall(r"```bash\n(.*?)```", step, re.S) if "awk" in c]
    out = subprocess.run(
        ["bash", "-c", command.replace("vX.Y.Z", "v9.8.7")],
        cwd=ROOT, capture_output=True, text=True, check=True, timeout=30,
    ).stdout
    base = "https://github.com/apyrobo/Apyrobo/blob/v9.8.7/"
    assert out.strip() == _highlights().strip().replace("](", f"]({base}")
    assert f"]({base}docs/mcp.md#name-the-places)" in out
