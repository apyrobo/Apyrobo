"""plan_task and execute_task read the policy file's place names.

A name stands for its coordinates and nothing else: a task that names an unknown
place, a near miss or more than the planner reads is refused, and no name opens a
no-go zone.
"""

from __future__ import annotations

import json

import pytest

from apyrobo.mcp_server import build_server
from apyrobo.place_names import place_key, resolve_places

PLACES = {
    "kitchen": [4.0, 1.5], "dock 3": [5.0, 1.0], "Dock 3 north": [5.0, 4.0],
    "sofa": [-1.0, 2.0], "vault": [8.0, 8.0],
}


@pytest.fixture
def server(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"places": PLACES, "no_go_zones": ["7,7,9,9"]}), encoding="utf-8")
    return build_server(policy_file=path)


def call(server, name, **arguments):
    return server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    })["result"]


def plan(server, task):
    return json.loads(call(server, "plan_task", task=task)["content"][0]["text"])


def drives(result):
    return [
        (s["parameters"]["x"], s["parameters"]["y"])
        for s in result["steps"] if s["skill_id"].startswith("navigate_to")
    ]


HERE = (0.0, 0.0)
KITCHEN, DOCK_3, NORTH, SOFA = (4.0, 1.5), (5.0, 1.0), (5.0, 4.0), (-1.0, 2.0)


@pytest.mark.parametrize("task, targets", [
    ("go to the kitchen", [KITCHEN]),
    ("Go to The  KITCHEN.", [KITCHEN]),
    ("drive to dock 3", [DOCK_3]),
    ("go to dock 3 north", [NORTH]),
    ("go to the sofa and stop", [SOFA]),
    ("go to the sofa, please", [SOFA]),
    ("go to the kitchen (4, 1.5)", [KITCHEN]),
    ("pick up the box at the kitchen", [KITCHEN]),
    ("deliver the package to dock 3", [HERE, DOCK_3]),
    ("deliver from the kitchen to dock 3", [KITCHEN, DOCK_3]),
    ("deliver the package from here to dock 3", [HERE, DOCK_3]),
    ("deliver from the kitchen to (2, 2)", [KITCHEN, (2.0, 2.0)]),
    ("deliver from 2, 2 to the kitchen", [(2.0, 2.0), KITCHEN]),
    ("pick up the box at the sofa and bring it to dock 3", [SOFA, DOCK_3]),
])
def test_a_name_is_planned_as_its_coordinates(server, task, targets):
    result = plan(server, task)
    assert result.get("reason") is None
    assert result["can_proceed"] is True
    assert drives(result) == targets


@pytest.mark.parametrize("task", [
    "go to the kitchen at 0.2 m/s", "go to the kitchen at speed 0.2",
    "go to the kitchen at a speed of 0.2", "go to the kitchen at 20 cm/s",
])
def test_a_speed_after_a_name_is_kept(server, task):
    result = plan(server, task)
    assert drives(result) == [KITCHEN]
    assert result["steps"][0]["parameters"]["speed"] == 0.2


def test_the_plan_says_which_place_each_name_meant(server):
    assert plan(server, "go to the kitchen")["places"] == {"kitchen": {"x": 4.0, "y": 1.5}}


REFUSED = [
    # unknown names and near misses
    "go to the garage", "go to dock 30", "go to dock 3.5", "go to dock 3b", "go to dock",
    "go to dock-3", "go to the kitchen table", "go to the kitchens", "go to docks 3",
    "go to the front of the kitchen", "go to my kitchen", "go to the kitchen's door",
    "go next to the kitchen", "navigate close to the kitchen",
    # more than the planner reads
    "go to dock 3 and 4", "go to dock 3, 4", "go to dock 3 to 5", "go to dock 3 or the kitchen",
    "go to the kitchen then to the garage", "go to the kitchen and the sofa",
    "go to the kitchen, then go to the sofa", "go to the kitchen and come back",
    "go to the kitchen and take a photo", "go to the kitchen at (3, 3)",
    "go to the kitchen (3, 3)", "deliver from (1, 1) to dock 3 (4, 4)",
    "go to the kitchen at 0.2", "go to the kitchen at full speed",
    "avoid the sofa and go to the kitchen", "go to the kitchen avoiding the sofa",
    "go to the kitchen, not the dock 3", "go to the kitchen if the door is open",
    # a delivery whose ends are not both clear
    "deliver from the garage to dock 3", "deliver from the kitchen to the garage",
    "deliver from the kitchen", "deliver to dock 3 from the kitchen",
    "deliver to dock 3 from (1, 1)", "deliver to the kitchen at (3, 3)",
    "deliver from the kitchen and the garage to dock 3",
    "deliver from the kitchen and the sofa to dock 3",
    "deliver from the kitchen to the sofa to dock 3",
    "deliver to dock 3 and the sofa", "bring the package at the sofa at the kitchen",
    "bring me the cup from the kitchen",
]


@pytest.mark.parametrize("task", REFUSED)
def test_a_task_it_cannot_read_whole_moves_nothing(server, task):
    result = plan(server, task)
    assert result["can_proceed"] is False and result["reason"], result
    assert result["steps"] == []
    assert "places" not in result
    run = call(server, "execute_task", task=task)
    assert run["isError"] is True
    assert server.toolbox.robot.get_position() == (0.0, 0.0)


@pytest.mark.parametrize("task", ["go to the garage", "deliver from the garage to dock 3"])
def test_an_unknown_place_gets_the_known_names(server, task):
    text = call(server, "execute_task", task=task)["content"][0]["text"]
    assert "knows by name: kitchen, dock 3, Dock 3 north, sofa, vault." in text


def test_a_negation_keeps_its_own_answer(server):
    reason = plan(server, "go to the kitchen, not the sofa")["reason"]
    assert "negation" in reason


def test_execute_drives_to_the_named_place(server):
    result = call(server, "execute_task", task="go to the kitchen")
    assert not result.get("isError"), result
    assert server.toolbox.robot.get_position() == KITCHEN


def test_a_name_opens_no_zone(server):
    result = call(server, "execute_task", task="go to the vault")
    assert result["isError"] is True
    assert result["structuredContent"]["code"] == "collision_zone"
    assert server.toolbox.robot.get_position() == (0.0, 0.0)


def test_the_question_to_the_user_shows_the_coordinates(server):
    prompt = server.toolbox.confirmation_prompt("execute_task", {"task": "go to the kitchen"})
    assert "Drive to x=4.0, y=1.5" in prompt


def test_the_instructions_say_tasks_read_the_names(server):
    assert "or name it in plan_task or execute_task, like 'go to kitchen'" in server.instructions()


def test_another_planner_is_not_given_the_names(server):
    class Other:
        provider = object()

    server.toolbox.agent = Other()
    assert "are not given the names" in server.instructions()


def test_without_places_the_refusal_is_as_before():
    reason = plan(build_server(), "go to the kitchen")["reason"]
    assert reason.startswith("No target") and "by name" not in reason


def test_a_name_the_drive_does_not_use_is_refused(server):
    made = plan(server, "go to (3, 3) near the kitchen")
    assert drives(made) == []
    assert "'near'" in made["reason"]


def test_a_name_without_a_letter_is_never_read_as_a_place():
    assert resolve_places("go to 3 4", {"3 4": (9.0, 9.0)}).text == "go to 3 4"


def test_a_leading_the_does_not_make_another_name(tmp_path):
    assert place_key("The  Dock") == place_key("dock") == "dock"
    path = tmp_path / "policy.yaml"
    path.write_text("places: {dock: [1, 2], the dock: [3, 4]}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="are the same name"):
        build_server(policy_file=path)
