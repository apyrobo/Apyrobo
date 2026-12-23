"""docs/skill_authoring.md tables match the code.

The Built-in Skills Reference lists every skill in BUILTIN_SKILLS with its
capability and retry count, and the Check Types table names every
precondition type the executor acts on, including ``sensor`` and the
condition names it understands.
"""

from __future__ import annotations

import re
from pathlib import Path

from apyrobo import Robot, SkillExecutor
from apyrobo.core.schemas import CapabilityType
from apyrobo.sensors.pipeline import WorldState
from apyrobo.skills.skill import BUILTIN_SKILLS, Condition, Skill

GUIDE = Path(__file__).resolve().parent.parent / "docs" / "skill_authoring.md"


def _section(heading: str) -> str:
    text = GUIDE.read_text()
    start = text.index(heading)
    nxt = text.find("\n#", start + len(heading))
    return text[start:] if nxt == -1 else text[start:nxt]


def _table_rows(section: str) -> list[list[str]]:
    rows = []
    for line in section.splitlines():
        if line.startswith("|") and not line.startswith("|--"):
            rows.append([c.strip() for c in line.strip("|").split("|")])
    return rows[1:]  # drop the header


def test_builtin_table_lists_every_builtin_skill() -> None:
    rows = _table_rows(_section("## Built-in Skills Reference"))
    listed = {r[0].strip("`"): r for r in rows}
    assert set(listed) == set(BUILTIN_SKILLS)
    for skill_id, skill in BUILTIN_SKILLS.items():
        row = listed[skill_id]
        assert row[1] == skill.required_capability.name, skill_id
        assert int(row[3]) == skill.retry_count, skill_id


def test_place_object_row_says_current_position() -> None:
    rows = _table_rows(_section("## Built-in Skills Reference"))
    place = next(r for r in rows if r[0] == "`place_object`")
    assert "current position" in place[2]
    assert "current position" in BUILTIN_SKILLS["place_object"].description


def test_policy_skills_link_resolves() -> None:
    section = _section("## Built-in Skills Reference")
    for target in re.findall(r"\]\(([^)#]+)\)", section):
        assert (GUIDE.parent / target).exists(), target


def test_check_types_table_names_sensor_conditions() -> None:
    rows = _table_rows(_section("### Check Types"))
    types = {r[0].strip("`") for r in rows}
    assert {"capability", "state", "speed", "sensor", "custom"} <= types
    sensor = next(r for r in rows if r[0] == "`sensor`")
    for name in (
        "object_visible",
        "path_clear",
        "no_obstacle_within",
        "contact_detected",
        "gps_fix",
    ):
        assert name in sensor[2], name


def _skill(cond: Condition) -> Skill:
    return Skill(
        skill_id="probe",
        name="Probe",
        required_capability=CapabilityType.CUSTOM,
        preconditions=[cond],
    )


def test_sensor_condition_fails_without_world_state() -> None:
    robot = Robot.discover("mock://guide_sensor")
    executor = SkillExecutor(robot)
    ok, reason = executor.check_preconditions(
        _skill(Condition(name="gps_fix", check_type="sensor")), robot
    )
    assert not ok
    assert "World state unavailable" in reason


def test_sensor_condition_reads_the_world_state_provider() -> None:
    robot = Robot.discover("mock://guide_sensor")
    world = WorldState()
    executor = SkillExecutor(robot, world_state_provider=world)
    gps = _skill(Condition(name="gps_fix", check_type="sensor"))
    ok, _ = executor.check_preconditions(gps, robot)
    assert not ok
    world.metadata["gps_fix"] = True
    ok, _ = executor.check_preconditions(gps, robot)
    assert ok


def test_unknown_sensor_condition_refuses() -> None:
    robot = Robot.discover("mock://guide_sensor")
    executor = SkillExecutor(robot, world_state_provider=WorldState())
    ok, reason = executor.check_preconditions(
        _skill(Condition(name="lidar_warm", check_type="sensor")), robot
    )
    assert not ok
    assert "'lidar_warm'" in reason and "'gps_fix'" in reason
