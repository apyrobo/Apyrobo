"""docs/api_reference.md's SafetyPolicy and Skill sections must match the code.

The SafetyPolicy table left out four constructor parameters. Two of them,
``allowed_areas`` and ``watchdog_interval``, were already named by the
``check_zones_during_move`` row, so a reader could not find how to set the
areas that row talks about. The Skill section listed six built-in skills when
``BUILTIN_SKILLS`` has eight.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

from apyrobo import BUILTIN_SKILLS, SafetyPolicy

DOC = Path(__file__).resolve().parents[1] / "docs" / "api_reference.md"


def _section(heading: str) -> str:
    text = DOC.read_text(encoding="utf-8")
    start = text.index(heading)
    end = text.index("\n---", start)
    return text[start:end]


def _policy_rows() -> dict[str, str]:
    rows = {}
    for line in _section("### `SafetyPolicy`").splitlines():
        m = re.match(r"\| `(\w+)` \|", line)
        if m:
            rows[m.group(1)] = line
    return rows


def test_every_policy_parameter_has_a_row() -> None:
    rows = _policy_rows()
    params = [p for p in inspect.signature(SafetyPolicy.__init__).parameters if p != "self"]
    missing = [p for p in params if p not in rows]
    assert not missing, f"SafetyPolicy table is missing {missing}"


def test_policy_defaults_match_code() -> None:
    rows = _policy_rows()
    for name, param in inspect.signature(SafetyPolicy.__init__).parameters.items():
        if name == "self":
            continue
        default = param.default
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", rows[name].strip("|"))]
        shown = cells[2].strip("`")
        if default is None and name in ("collision_zones", "allowed_areas"):
            assert shown == "[]", f"{name}: expected [] (None means empty), got {shown}"
        else:
            expected = f'"{default}"' if isinstance(default, str) else repr(default)
            assert shown == expected, f"{name}: doc says {shown}, code {default!r}"


def test_allowed_areas_refuses_a_target_outside() -> None:
    from apyrobo import Robot, SafetyEnforcer
    from apyrobo.safety.enforcer import SafetyViolation

    robot = Robot.discover("mock://api_ref_areas")
    enforcer = SafetyEnforcer(
        robot,
        SafetyPolicy(
            allowed_areas=[{"x_min": 0, "x_max": 5, "y_min": 0, "y_max": 5}],
            move_timeout=None,
        ),
    )
    try:
        try:
            enforcer.move(9, 9)
        except SafetyViolation:
            pass
        else:
            raise AssertionError("a target outside every allowed area was not refused")
        assert "refused" in _policy_rows()["allowed_areas"]
    finally:
        enforcer.stop()


def test_builtin_skills_listed() -> None:
    line = next(
        ln for ln in _section("### `Skill`").splitlines() if ln.startswith("**Built-in skills:**")
    )
    listed = set(re.findall(r"`(\w+)`", line))
    assert listed == set(BUILTIN_SKILLS)
