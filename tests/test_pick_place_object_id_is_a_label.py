"""pick_object and place_object say what they do: close or open the gripper.

Neither handler finds or checks an object, so object_id is only a label kept
in the log. A pick with no object_id still closes the gripper (a gripper skill
that closes on whatever is there is a real use); the descriptions and the
skill authoring guide say so instead of promising to pick "an object".
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

import apyrobo.skills.builtins  # noqa: F401  (registers the handlers)
from apyrobo.core.robot import Robot
from apyrobo.skills.discovery import SkillDiscovery
from apyrobo.skills.handlers import dispatch
from apyrobo.skills.skill import BUILTIN_SKILLS

DOCS = Path(__file__).resolve().parents[1] / "docs" / "skill_authoring.md"


def test_pick_without_object_id_still_closes_the_gripper() -> None:
    robot = Robot.discover("mock://pick_label")
    assert dispatch("pick_object", robot, {}) is True


@pytest.mark.parametrize(
    ("skill_id", "action"),
    [("pick_object", "gripper_close"), ("place_object", "gripper_open")],
)
def test_handler_logs_the_object_id_it_was_given(skill_id, action, caplog) -> None:
    robot = Robot.discover("mock://pick_label")
    with caplog.at_level(logging.INFO, logger="apyrobo.skills.builtins"):
        dispatch(skill_id, robot, {"object_id": "box_1"})
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith(skill_id)]
    assert lines, caplog.text
    assert "object_id='box_1'" in lines[-1]
    assert action in lines[-1]


def test_handler_logs_a_missing_object_id_as_none(caplog) -> None:
    robot = Robot.discover("mock://pick_label")
    with caplog.at_level(logging.INFO, logger="apyrobo.skills.builtins"):
        dispatch("pick_object", robot, {})
    assert any("pick_object object_id=None" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("skill_id", ["pick_object", "place_object"])
def test_descriptions_say_object_id_is_a_log_label(skill_id) -> None:
    desc = BUILTIN_SKILLS[skill_id].description
    assert "gripper" in desc
    assert "object_id" in desc and "log" in desc


def test_pick_description_does_not_promise_to_find_an_object() -> None:
    desc = BUILTIN_SKILLS["pick_object"].description
    assert "not used to find or check the object" in desc


def test_discovery_manifests_say_the_same() -> None:
    manifests = {m.name: m for m in SkillDiscovery().scan_library()}
    for skill_id in ("pick_object", "place_object"):
        desc = manifests[skill_id].description
        assert "gripper" in desc and "object_id" in desc and "log" in desc


def test_skill_authoring_reference_says_object_id_is_a_label() -> None:
    text = DOCS.read_text(encoding="utf-8")
    rows = {
        line.split("|")[1].strip(): line
        for line in text.splitlines()
        if line.startswith("| `pick_object`") or line.startswith("| `place_object`")
    }
    assert "not used to find or check the object" in rows["`pick_object`"]
    assert "only kept in the log" in rows["`place_object`"]


@pytest.mark.parametrize("skill_id", ["pick_object", "place_object"])
def test_skill_package_json_matches_the_builtin(skill_id) -> None:
    import json

    root = Path(__file__).resolve().parents[1]
    spec = json.loads(
        (root / f"skills/builtin-skills/skills/{skill_id}.json").read_text(encoding="utf-8")
    )
    assert spec["description"] == BUILTIN_SKILLS[skill_id].description
