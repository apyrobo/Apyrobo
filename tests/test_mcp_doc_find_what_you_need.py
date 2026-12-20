"""docs/mcp.md "Find what you need" stays a working way in.

The table sits right after the introduction and every link in it must land on
a heading of docs/mcp.md. The availability note sits at the top of "Try it in
a minute", next to the command it qualifies.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "mcp.md"
HEADING = "## Find what you need"


def _doc() -> str:
    return DOC.read_text(encoding="utf-8")


def _section(heading: str) -> str:
    doc = _doc()
    assert heading in doc
    return doc.split(heading, 1)[1].split("\n## ", 1)[0]


def _slug(heading: str) -> str:
    # GitHub's anchor rule: lower case, drop punctuation except - and _,
    # spaces become hyphens.
    text = heading.strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def _anchors() -> set[str]:
    in_code = False
    anchors = set()
    for line in _doc().splitlines():
        if line.startswith("```"):
            in_code = not in_code
            continue
        if not in_code and line.startswith("#"):
            anchors.add(_slug(line.lstrip("#")))
    return anchors


def _links() -> list[str]:
    return re.findall(r"\]\(([^)]+)\)", _section(HEADING))


def test_table_comes_right_after_the_introduction():
    doc = _doc()
    headings = [line for line in doc.splitlines() if line.startswith("## ")]
    assert headings[0] == HEADING
    assert doc.index(HEADING) < doc.index("## Why the limits live outside the model")


def test_every_link_lands_on_a_heading():
    links = _links()
    assert len(links) >= 9
    anchors = _anchors()
    for link in links:
        assert link.startswith("#"), f"{link} should point inside docs/mcp.md"
        assert link[1:] in anchors, f"{link} matches no heading in docs/mcp.md"


def test_table_covers_what_readers_come_for():
    links = set(_links())
    for anchor in (
        "#try-it-in-a-minute",
        "#let-apyrobo-print-the-snippet",
        "#options",
        "#name-the-places",
        "#on-a-ros-2-robot-or-a-gazebo-sim",
        "#stopping-a-move",
        "#refusal-codes",
        "#keep-an-audit-log",
        "#troubleshooting",
    ):
        assert anchor in links, f"'Find what you need' has no link to {anchor}"


def test_availability_note_opens_try_it_in_a_minute():
    section = _section("## Try it in a minute").lstrip("\n")
    assert section.startswith("> **Availability:**")
    assert _doc().count("> **Availability:**") == 1
