"""The rule planner runs a built-in skill only when the task asks for it.

A task no keyword matched was compared with every skill's description, so one
shared word was enough: "drop the object" and "go near (1, 1)" ran pick_object
and reported "completed". "pick the box at (1, 1)" closed the gripper where the
robot stood, without driving to (1, 1).
"""

from __future__ import annotations

import pytest

from apyrobo import Agent, Robot, Skill, SkillLibrary
from apyrobo.mcp_server import build_server
from apyrobo.skills.agent import RuleBasedProvider

NOT_A_BUILT_IN = [
    "drop the object",
    "release the object",
    "let go of the object",
    "go near (1, 1)",
    "wait near the door",
    "hold current position",
    "stay in place",
    "stay in-place",
    "replace the battery",
    "find a nice place",
    "run to the door",
    # The skill acts where the robot is; the place would be dropped.
    "pick the box at (1, 1)",
    "place the box at (1, 1)",
]
BY_NAME = [
    ("pick the cup", "pick_object"),
    ("place_object", "place_object"),  # the warehouse demo sends the skill id
    ("place the box", "place_object"),
    ("please place the box", "place_object"),
    ("I want you to pick the cup", "pick_object"),
    ("robot, place it here", "place_object"),
    ("let's pick the cup", "pick_object"),
]


def execute_task(server, task):
    result = server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "execute_task", "arguments": {"task": task}},
    })["result"]
    return result["isError"], result["content"][0]["text"]


def planned(agent, task):
    graph = agent.plan(task, Robot.discover("mock://turtlebot4"))
    return [s.skill_id.rsplit("_", 1)[0] for s in graph.get_execution_order()]


@pytest.mark.parametrize("task", NOT_A_BUILT_IN)
def test_a_shared_word_does_not_run_a_built_in(task):
    assert planned(Agent(provider="rule"), task) == []
    is_error, text = execute_task(build_server("mock://turtlebot4"), task)
    assert is_error
    assert text.startswith("Not planned: the rule planner did not recognise this task")


@pytest.mark.parametrize(("task", "skill_id"), BY_NAME)
def test_a_built_in_asked_for_by_name_still_runs(task, skill_id):
    assert planned(Agent(provider="rule"), task) == [skill_id]


def test_a_pick_with_a_place_in_the_wording_it_reads_drives_there_first():
    assert planned(Agent(provider="rule"), "pick up the box at (1, 1)") == [
        "navigate_to", "pick_object",
    ]


def test_your_own_skill_is_still_found_by_its_description():
    skill = {
        "skill_id": "sweep", "name": "Sweep", "description": "Clean the floor",
        "required_capability": "custom", "parameters": {},
    }
    plan = RuleBasedProvider().plan("clean near the door", [skill], ["custom"])
    assert [step["skill_id"] for step in plan] == ["sweep"]


def test_your_own_drop_skill_is_found_next_to_the_built_ins():
    library = SkillLibrary()
    library.load_json(Skill(
        skill_id="open_gripper", name="open_gripper",
        description="Drop the held object",
    ).to_json())
    assert planned(Agent(provider="rule", library=library), "drop the object") == [
        "open_gripper",
    ]
