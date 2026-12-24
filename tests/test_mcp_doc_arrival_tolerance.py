"""docs/mcp.md must say where the 0.25 m arrival tolerance comes from.

The ``ros2://`` arrival check compares the map-frame pose after Nav2's
success with ``GOAL_TOLERANCE_M``. A user whose robot runs a different
``xy_goal_tolerance`` needs to know that the 0.25 m is Nav2's default, not
their setting, and that the check reads position only.
"""
from __future__ import annotations

import re
from pathlib import Path

from apyrobo.core import ros2_bridge

DOC = Path(__file__).resolve().parent.parent / "docs" / "mcp.md"


def _paragraph(start: str) -> str:
    text = DOC.read_text(encoding="utf-8")
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text)]
    found = [p for p in paragraphs if p.startswith(start)]
    assert len(found) == 1, found
    return found[0]


def test_the_doc_names_nav2_default_as_the_source():
    paragraph = _paragraph("The 0.25 m is Nav2's default `xy_goal_tolerance`")
    assert "SimpleGoalChecker" in paragraph
    assert "does not read the value your robot is tuned to" in paragraph


def test_the_doc_says_what_a_looser_and_a_tighter_tuning_see():
    paragraph = _paragraph("The 0.25 m is Nav2's default `xy_goal_tolerance`")
    assert "tuned looser" in paragraph and "still gets an `arrival_note`" in paragraph
    assert "tuned tighter" in paragraph and "gets no note" in paragraph


def test_the_doc_says_position_only():
    paragraph = _paragraph("The 0.25 m is Nav2's default `xy_goal_tolerance`")
    assert "checks position only, not heading" in paragraph


def test_the_doc_value_matches_the_code():
    src = Path(ros2_bridge.__file__).read_text(encoding="utf-8")
    match = re.search(r"GOAL_TOLERANCE_M\s*=\s*([0-9.]+)", src)
    assert match, "GOAL_TOLERANCE_M not found in ros2_bridge.py"
    value = float(match.group(1))
    assert f"`tolerance_m` ({value:g} m)" in " ".join(DOC.read_text(encoding="utf-8").split())
    assert _paragraph(f"The {value:g} m is Nav2's default `xy_goal_tolerance`")
