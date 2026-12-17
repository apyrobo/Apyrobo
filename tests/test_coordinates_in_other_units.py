"""A place in centimetres or feet is refused, not driven to in metres.

The rule planner reads every coordinate as metres and dropped a unit written
after the pair, so "go to (200, 300) cm" drove to 200 m, 300 m and reported
completed.
"""

from __future__ import annotations

import json

import pytest

from apyrobo import Agent, MockAdapter, Robot, SafetyEnforcer
from apyrobo.mcp_server import build_server

OTHER_UNIT = [
    "go to (200, 300) cm",
    "go to (200, 300)cm",
    "go to (200, 300 cm)",
    "go to 200, 300 cm",
    "go to (200, 300) in cm",
    "go to (200, 300) [cm]",
    "in centimetres, go to (200, 300)",
    "go to (2000, 3000) millimeters at 0.3 m/s",
    "go to 2, 3 feet",
    "go to (2, 3) ft at 0.3 m/s",
    "Go to (78, 118) IN",
    "go to (78, 118) in at 0.3 m/s",
    "go to (78.5, -118) inches",
    "go to (2, 3) km",
    "pick up the box at (200, 300) cm",
    "deliver from (100, 100) cm to (500, 100) cm",
]
STILL_PLANNED = [
    "go to (2, 3)",
    "go to (2, 3) m",
    "go to (2, 3) meters",
    "go to (2, 3) in metres",
    "go to (2, 3) at 30 cm/s",
    "go to (2, 3) at 1 ft/s",
    "go to (2, 3) at 1 km/h",
    "go to (2, 3) in the kitchen",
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
    agent = Agent(provider="rule")
    result = agent.execute(task, SafetyEnforcer(Robot("mock://r", adapter)))
    return adapter.drives, agent.last_refusal, result


@pytest.mark.parametrize("task", OTHER_UNIT)
def test_another_unit_does_not_move_the_robot(task):
    drives, refusal, result = execute(task)
    assert drives == []
    assert "unit other than metres" in refusal
    assert result.status.value == "failed"


@pytest.mark.parametrize("task", STILL_PLANNED)
def test_metres_and_speed_units_still_drive(task):
    drives, refusal, _ = execute(task)
    assert refusal is None
    assert drives == [(2.0, 3.0)]


@pytest.mark.parametrize("task", ["go to (200, 300) cm", "go to x=200 y=300 cm"])
def test_mcp_refuses_and_does_not_move(task):
    server = build_server()

    def call(name, **arguments):
        return server.handle({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        })["result"]

    plan = json.loads(call("plan_task", task=task)["content"][0]["text"])
    assert plan["steps"] == [] and plan["can_proceed"] is False
    assert "unit other than metres" in plan["reason"]
    reply = call("execute_task", task=task)
    assert reply["isError"] is True
    assert "unit other than metres" in reply["content"][0]["text"]
