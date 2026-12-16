"""The [Unreleased] Highlights block stays short and its links keep working."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CHANGELOG = ROOT / "CHANGELOG.md"
LINK = re.compile(r"\]\(([^)#\s]+)#([^)\s]+)\)")


def _highlights() -> str:
    text = CHANGELOG.read_text(encoding="utf-8")
    unreleased = text.split("## [Unreleased]", 1)[1].split("\n## [", 1)[0]
    assert "### Highlights" in unreleased, "[Unreleased] has no Highlights block"
    assert unreleased.index("### Highlights") < unreleased.index("### Added")
    return unreleased.split("### Highlights", 1)[1].split("\n### ", 1)[0]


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
        ("one-click bundle", "build from the repo", "packaging/mcpb/README.md#build-and-check"),
    ],
)
def test_newest_safety_features_are_listed_with_their_limits(feature, caveat, link):
    [bullet] = [b for b in _bullets(_highlights()) if feature in " ".join(b.split())]
    text = " ".join(bullet.split())
    assert caveat in text
    assert f"]({link})" in text


def test_drive_time_highlight_matches_the_default_interval():
    from apyrobo.safety.enforcer import SafetyPolicy

    policy = SafetyPolicy()
    assert policy.check_zones_during_move is False
    [bullet] = [b for b in _bullets(_highlights()) if "--check-zones-during-move" in b]
    text = " ".join(bullet.split())
    assert f"every {policy.watchdog_interval:g} s unless `--watchdog-interval`" in text
    assert "off by default" in text
