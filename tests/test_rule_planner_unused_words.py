"""The rule planner refuses a task with a word its plan makes no use of.

It matches keywords, so 'pretend to go to (1, 1)', 'go to (1, 1) twice' and
'why did you go to (1, 1)?' used to drive there and report completed.
"""

from __future__ import annotations

import json

import pytest

from apyrobo.core.robot import Robot
from apyrobo.mcp_server import build_server
from apyrobo.skills.agent import Agent, RuleBasedProvider

UNUSED = [
    ("pretend to go to (1, 1)", "pretend"),
    ("almost go to (1, 1)", "almost"),
    ("tomorrow go to (1, 1)", "tomorrow"),
    ("go to (1, 1) twice", "twice"),
    ("the last robot to go to (1, 1) crashed", "last"),
    ("why did you go to (1, 1)?", "why"),
    ("is it safe to go to (1, 1)?", "is"),
    ("should the robot go to (1, 1)?", "should"),
    ("did you go to (1, 1)?", "did"),
    ("how long would it take to go to (1, 1)?", "how"),
    ("go to (1, 1) backwards", "backwards"),
    ("go to (1, 1) facing north", "facing"),
    ("go to (1, 1) in 10 seconds", "in"),
    ("wait 5 seconds then go to (1, 1)", "wait"),
    ("go to (2, 3) in the kitchen", "in"),
    ("go to the left of (1, 1)", "left"),
    ("go to somewhere near (1, 1)", "somewhere"),
    ("go to (1, 1) 5", "5"),
    ("can you go to (1, 1) tomorrow?", "tomorrow"),
    ("pretend to pick up the box at (1, 1)", "pretend"),
    ("deliver the package from (1, 1) to (2, 1) twice", "twice"),
    ("pretend to deliver the package to (1, 1)", "pretend"),
    ("pretend to rotate 90 degrees", "pretend"),
    ("rotate 90 degrees slowly", "slowly"),
]
USED = [
    "go to (1, 1)",
    "move to 1 1",
    "drive to x=1 y=1",
    "navigate to (1, 1) m",
    "can you go to (1, 1)?",
    "Could you please go to (1, 1) now?",
    "I'd like you to go to (1, 1)",
    "robot, go to (1, 1), thanks!",
    "go to the desk at (1, 1)",
    "go to the big red desk at (1, 1)",
    "go to position (1, 1)",
    "go to (1, 1) at 0.2 m/s",
    "go to (1, 1) at 0.2 m/sec",
    "go to (1, 1) at a speed of 20 cm/s",
    "go to (1, 1) with a speed of 0.2 m/s",
    "go to (1, 1) and stop",
    "go to (1, 1) and after that stop",
    "go to (1, 1) then tell me where you are",
    "pick up the red box at (1, 1)",
    "please deliver the package to the dock at (1, 1)",
    "pick up the cup at (1, 1) and bring it to (2, 1)",
    "deliver from (1, 1) to (2, 1) and place it on the shelf",
]
TURNS = [
    "rotate 90 degrees",
    "turn right by 45 degrees",
    "please turn 90 degrees to the left",
    "rotate the robot 90 degrees counter-clockwise",
    "rotate 1.5 rad in place",
]


def call(server, name, **arguments):
    result = server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    })["result"]
    return result["isError"], result["content"][0]["text"]


def pose(server):
    state = json.loads(call(server, "robot_status")[1])
    return state["position"], state["heading_rad"]


@pytest.mark.parametrize("task, word", UNUSED)
def test_an_unused_word_is_named_and_nothing_moves(task, word):
    server = build_server("mock://turtlebot4")
    before = pose(server)
    is_error, text = call(server, "execute_task", task=task)
    assert is_error
    assert text.startswith("Not planned:")
    assert f"'{word}'" in text
    assert pose(server) == before
    plan = json.loads(call(server, "plan_task", task=task)[1])
    assert plan["can_proceed"] is False and plan["steps"] == []


@pytest.mark.parametrize("task", USED + TURNS)
def test_a_task_whose_words_all_count_still_runs(task):
    server = build_server("mock://turtlebot4")
    before = pose(server)
    is_error, text = call(server, "execute_task", task=task)
    assert not is_error, text
    assert pose(server) != before


def test_slowly_gets_a_hint_to_write_a_speed():
    _, text = call(
        build_server("mock://turtlebot4"), "execute_task", task="go to (1, 1) slowly"
    )
    assert "'slowly'" in text
    assert "at 0.2 m/s" in text


@pytest.mark.parametrize(
    "task, start",
    [
        ("don't go to (1, 1)", "negation"),
        ("go to (1, 1) if it is safe", "condition"),
        ("go to (1, 1) and come back", "come back"),
        ("go to (1, 1) then wait 5 seconds", "after the drive"),
    ],
)
def test_a_more_helpful_refusal_is_kept(task, start):
    _, text = call(build_server("mock://turtlebot4"), "execute_task", task=task)
    assert start in text


@pytest.mark.parametrize(
    "task", ["stop right now, whatever you are doing", "please just stop it"]
)
def test_a_stop_is_never_refused_for_its_wording(task):
    is_error, text = call(build_server("mock://turtlebot4"), "execute_task", task=task)
    assert not is_error, text


def test_the_python_agent_refuses_too():
    agent = Agent(provider="rule")
    assert len(agent.plan("pretend to go to (1, 1)", Robot.discover("mock://tb4"))) == 0
    assert "'pretend'" in agent.last_refusal


def test_a_skill_of_your_own_is_not_checked():
    assert RuleBasedProvider.unread_word("sweep the hall twice", ["warehouse_sweep"]) is None
