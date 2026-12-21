"""The rule planner reads the other ordinary ways to ask for one drive.

"head to the kitchen", "return to the dock", "take me to the kitchen" and the
like asked for the same drive as "go to ..." and were refused as not
understood. They now plan that drive, through every check "go to" goes through.
"""

from __future__ import annotations

import json

import pytest

from apyrobo.mcp_server import build_server
from apyrobo.skills.agent import RuleBasedProvider


def plan(server, task):
    result = server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "plan_task", "arguments": {"task": task}},
    })["result"]
    return json.loads(result["content"][0]["text"])


def drives(found):
    return [
        (s["parameters"]["x"], s["parameters"]["y"])
        for s in found["steps"] if s["skill_id"].startswith("navigate_to")
    ]


@pytest.fixture
def with_places(tmp_path):
    path = tmp_path / "policy.yaml"
    path.write_text("places: {kitchen: [4.0, 1.5], dock: [0.5, 0.5]}\n", encoding="utf-8")
    return build_server(policy_file=path)


@pytest.mark.parametrize("task, target", [
    ("head to the kitchen", (4.0, 1.5)),
    ("return to the dock", (0.5, 0.5)),
    ("go back to the dock", (0.5, 0.5)),
    ("go over to the kitchen", (4.0, 1.5)),
    ("come to the dock", (0.5, 0.5)),
    ("travel to the kitchen", (4.0, 1.5)),
    ("proceed to the kitchen", (4.0, 1.5)),
    ("send the robot to the kitchen", (4.0, 1.5)),
    ("I want you to go to the kitchen", (4.0, 1.5)),
    ("take me to the kitchen", (4.0, 1.5)),
    ("Please head to the kitchen", (4.0, 1.5)),
    ("hey robot, return to the dock now", (0.5, 0.5)),
    ("head to (1, 2)", (1.0, 2.0)),
    ("proceed to (2, 3)", (2.0, 3.0)),
    ("Return to (0, 0).", (0.0, 0.0)),
])
def test_each_way_of_asking_plans_one_drive(with_places, task, target):
    found = plan(with_places, task)
    assert found["can_proceed"] is True, found.get("reason")
    assert drives(found) == [target]
    assert len(found["steps"]) == 1


def test_a_speed_still_applies(with_places):
    found = plan(with_places, "can you head to (1, 2) at 0.2 m/s?")
    assert found["can_proceed"] is True
    assert found["steps"][0]["parameters"]["speed"] == 0.2


@pytest.mark.parametrize("task, reason", [
    # The way back names no place: its own refusal, not a drive out only.
    ("go to (1, 1) and come back", "asks the robot to come back"),
    # No place called base: no target, and the reply lists the known places.
    ("return to base", "No target"),
    ("pretend to go to (1, 1)", "'pretend'"),
    ("head to the kitchen and take a photo", "something after the drive"),
    ("return to the dock then go to (1, 1)", "more than one place"),
    ("don't head to the kitchen", "negation"),
    ("head to the kitchen table", "No target"),
])
def test_what_go_to_refuses_stays_refused(with_places, task, reason):
    found = plan(with_places, task)
    assert found["can_proceed"] is False
    assert found["steps"] == []
    assert reason in found["reason"]


def test_a_task_not_understood_lists_the_places(with_places):
    found = plan(with_places, "fly to the moon")
    assert found["can_proceed"] is False
    assert "did not recognise this task" in found["reason"]
    assert found["reason"].endswith("The places it knows by name: kitchen, dock.")
    no_target = plan(with_places, "return to base")["reason"]
    assert no_target.endswith("The places it knows by name: kitchen, dock.")


def test_without_places_the_reply_is_unchanged():
    found = plan(build_server(), "fly to the moon")
    assert "places it knows" not in found["reason"]
    assert drives(plan(build_server(), "head to (1, 2)")) == [(1.0, 2.0)]


def test_come_to_a_stop_is_still_a_stop(with_places):
    found = plan(with_places, "come to a stop")
    assert [s["skill_id"] for s in found["steps"]] == ["stop_0"]


@pytest.mark.parametrize("task, expected", [
    ("head to the kitchen", "go to the kitchen"),
    ("I want you to go to (1, 1)", "go to (1, 1)"),
    ("Take me to the dock", "go to the dock"),
    ("go to (1, 1) and come back", "go to (1, 1) and come back"),
    ("go to (1, 1) then return to (0, 0)", "go to (1, 1) then return to (0, 0)"),
    ("come to a full stop", "come to a full stop"),
    ("pretend to go to (1, 1)", "pretend to go to (1, 1)"),
])
def test_only_the_start_of_a_task_is_rewritten(task, expected):
    assert RuleBasedProvider.drive_request(task) == expected


def test_python_callers_get_the_drive_too():
    steps = RuleBasedProvider().plan("travel to (3, 4)", [], [])
    assert steps == [{"skill_id": "navigate_to", "parameters": {"x": 3.0, "y": 4.0}}]


def test_a_custom_pattern_still_sees_the_words_as_sent():
    provider = RuleBasedProvider(patterns=[(r"return to dock", "go_to_dock")])
    assert provider.plan("return to dock", [], []) == [{"skill_id": "go_to_dock", "parameters": {}}]
