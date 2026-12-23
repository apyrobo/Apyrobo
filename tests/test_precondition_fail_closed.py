"""Unknown precondition check types and sensor names refuse the skill."""

from __future__ import annotations

import pytest

from apyrobo.core.robot import Robot
from apyrobo.core.schemas import CapabilityType
from apyrobo.sensors.pipeline import WorldState
from apyrobo.skills.executor import (
    KNOWN_CHECK_TYPES,
    SENSOR_CONDITIONS,
    SkillExecutor,
)
from apyrobo.skills.skill import BUILTIN_SKILLS, Condition, Skill, SkillStatus


def _skill(*conds: Condition) -> Skill:
    return Skill(
        skill_id="guarded",
        name="Guarded",
        required_capability=CapabilityType.CUSTOM,
        preconditions=list(conds),
    )


@pytest.fixture()
def robot() -> Robot:
    return Robot.discover("mock://fail_closed")


def test_typo_in_check_type_refuses_and_names_known_types(robot: Robot) -> None:
    executor = SkillExecutor(robot, world_state_provider=WorldState())
    cond = Condition(name="path_clear", check_type="sensr", parameters={"x": 1, "y": 1})
    ok, reason = executor.check_preconditions(_skill(cond), robot)
    assert not ok
    assert "'sensr'" in reason
    for known in KNOWN_CHECK_TYPES:
        assert repr(known) in reason


def test_typo_in_sensor_name_refuses_and_names_known_sensors(robot: Robot) -> None:
    executor = SkillExecutor(robot, world_state_provider=WorldState())
    cond = Condition(name="path_cler", check_type="sensor", parameters={"x": 1, "y": 1})
    ok, reason = executor.check_preconditions(_skill(cond), robot)
    assert not ok
    assert "'path_cler'" in reason
    for name in SENSOR_CONDITIONS:
        assert repr(name) in reason


def test_unknown_sensor_name_refuses_even_without_world_state(robot: Robot) -> None:
    executor = SkillExecutor(robot)
    cond = Condition(name="lidar_warm", check_type="sensor")
    ok, reason = executor.check_preconditions(_skill(cond), robot)
    assert not ok
    assert "'lidar_warm'" in reason


def test_refused_skill_does_not_run(robot: Robot) -> None:
    executor = SkillExecutor(robot, world_state_provider=WorldState())
    cond = Condition(name="robot_idle", check_type="stat")
    assert executor.execute_skill(_skill(cond)) == SkillStatus.FAILED


@pytest.mark.parametrize("check_type", ["capability", "speed", "custom"])
def test_documented_passing_types_still_pass(robot: Robot, check_type: str) -> None:
    executor = SkillExecutor(robot)
    ok, _ = executor.check_preconditions(
        _skill(Condition(name="anything", check_type=check_type)), robot
    )
    assert ok


def test_builtin_skill_conditions_use_known_types() -> None:
    for skill in BUILTIN_SKILLS.values():
        for cond in [*skill.preconditions, *skill.postconditions]:
            assert cond.check_type in KNOWN_CHECK_TYPES, (skill.skill_id, cond)
            if cond.check_type == "sensor":
                assert cond.name in SENSOR_CONDITIONS, (skill.skill_id, cond)
