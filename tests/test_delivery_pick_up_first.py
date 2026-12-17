"""A delivery that names its drop-off first is refused, not driven backwards.

The rule planner picks up at the first place and drops off at the last, so
"deliver the package to (5, 1) from (1, 1)" picked up at (5, 1), dropped off at
(1, 1) and reported completed.
"""

from __future__ import annotations

import json

import pytest

from apyrobo import Agent, MockAdapter, Robot, SafetyEnforcer
from apyrobo.mcp_server import build_server
from apyrobo.skills.agent import RuleBasedProvider

WRONG_WAY_ROUND = [
    "deliver the package to (5, 1) from (1, 1)",
    "deliver the package to (5, 1) from (1, 1) at 0.2 m/s",
    "bring the box over to x=5 y=1 from x=1 y=1",
    "Bring (5, 1) the box from (1, 1)",
    "deliver to (5, 1) from the shelf at (1, 1)",
    "deliver to (5, 1) the box at (1, 1)",
    "deliver the package to the desk at (5, 1), it is at (1, 1)",
    "deliver the package to (5, 1), pick it up at (1, 1)",
    "deliver the package to (5, 1) after picking it up at (1, 1)",
    # Two drop-offs: the first one was taken for the pick-up.
    "deliver packages to (1, 1) and (5, 1)",
]
PICK_UP_FIRST = [
    "deliver from (1, 1) to (5, 1)",
    "from (1, 1) bring the package to (5, 1)",
    "deliver the package at (1, 1) to (5, 1)",
    "transport the package (1, 1) to (5, 1)",
    "take the package from (1, 1) to (5, 1) at 0.2 m/s",
    "pick up the package at (1, 1) and deliver it to (5, 1)",
    "I want you to pick up the package at (1, 1) and bring it to (5, 1)",
    "go to (1, 1), pick up the package and bring it to (5, 1)",
    "go to (1, 1) to pick up the package and deliver it at (5, 1)",
    "go to (1, 1) and collect the package, then drive to (5, 1)",
    "go to the shelf at (1, 1), take the package and drop it at (5, 1)",
]


class Recorder(MockAdapter):
    def __init__(self) -> None:
        super().__init__("r")
        self.drives: list[tuple[float, float]] = []

    def move(self, x, y, speed=None):
        self.drives.append((x, y))
        return super().move(x, y, speed)


def execute(task):
    adapter = Recorder()
    robot = Robot("mock://r", adapter)
    agent = Agent(provider="rule")
    result = agent.execute(task, SafetyEnforcer(robot))
    return adapter.drives, agent, result


@pytest.mark.parametrize("task", WRONG_WAY_ROUND)
def test_drop_off_first_does_not_move_the_robot(task):
    drives, agent, _ = execute(task)
    assert drives == []
    assert "Name the pick-up first" in agent.last_refusal


@pytest.mark.parametrize("task", PICK_UP_FIRST)
def test_pick_up_first_still_drives_both_ends_in_order(task):
    drives, agent, _ = execute(task)
    assert agent.last_refusal is None
    assert drives == [(1.0, 1.0), (5.0, 1.0)]


@pytest.mark.parametrize("tool", ["plan_task", "execute_task"])
def test_mcp_refuses_and_says_how_to_word_it(tool):
    reply = build_server().handle({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": tool, "arguments": {"task": WRONG_WAY_ROUND[0]}},
    })["result"]
    text = reply["content"][0]["text"]
    assert "deliver from (1, 1) to (5, 1)" in text
    if tool == "plan_task":
        plan = json.loads(text)
        assert plan["steps"] == [] and plan["can_proceed"] is False
    else:
        assert reply["isError"] is True


@pytest.mark.parametrize("task", [
    "go to (5, 1) from (1, 1)",                 # no delivery
    "deliver to (5, 1)",                        # one place
    "deliver to (5, 1) from (5, 1)",            # the order changes nothing
])
def test_only_a_delivery_between_two_places_is_judged(task):
    assert RuleBasedProvider.pick_up_not_first(task) is False
