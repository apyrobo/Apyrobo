"""A delivery that names one place: is it the drop-off, and who says so?

``Agent`` refused "deliver the package to (5, 1)" as giving no coordinates,
while ``apyrobo mcp`` ran it from where the robot stood. ``apyrobo mcp`` also
took a lone pick-up place for the drop-off: "pick up the package at (1, 2)"
picked up where the robot stood, drove to (1, 2) and reported completed.
"""

from __future__ import annotations

import pytest

from apyrobo import Agent, MockAdapter, Robot, SafetyEnforcer
from apyrobo.core.schemas import TaskStatus
from apyrobo.mcp_server import RobotToolbox
from apyrobo.skills.agent import RuleBasedProvider
from apyrobo.swarm.bus import SwarmBus
from apyrobo.swarm.coordinator import SwarmCoordinator

HERE = (7.0, 6.0)

DROP_OFF = [
    "deliver the package to (5, 1)",
    "deliver the package to the dock at (5, 1)",
    "deliver at (5, 1)",
    "deliver to 5 1 at 0.2 m/s",
    "pick up the package and bring it to (5, 1)",
    "take the package to (5, 1)",
    "carry the box to x=5 y=1",
    "deliver the box from here to (5, 1)",
]
NOT_CLEARLY = [
    "pick up the package at (5, 1)",
    "get the package at (5, 1)",
    "go to the package at (5, 1)",
    "bring me the box from (5, 1)",
    "bring the box at (5, 1) to me",
    "deliver the package at (5, 1) to the dock",
    "deliver from (5, 1)",
    "deliver the package from the shelf to (5, 1)",
    "deliver package from 1 1 to 5 1",
]


class Recorder(MockAdapter):
    """Starts at HERE and records every drive."""

    def __init__(self, name: str = "r", position: tuple[float, float] = HERE) -> None:
        super().__init__(name)
        self.drives: list[tuple[float, float]] = []
        self._position = position

    def move(self, x, y, speed=None):
        self.drives.append((x, y))
        return super().move(x, y, speed)


def _setup(**kwargs):
    adapter = Recorder(**kwargs)
    return adapter, Robot("mock://r", adapter), Agent(provider="rule")


def _mcp_plan(robot, agent, task):
    return RobotToolbox(robot, SafetyEnforcer(robot), agent, "mock://r")._plan_task({"task": task})


@pytest.mark.parametrize("task", DROP_OFF)
def test_a_drop_off_alone_starts_from_where_the_robot_is(task):
    adapter, robot, agent = _setup()
    assert agent.execute(task, robot).status == TaskStatus.COMPLETED
    assert adapter.drives == [HERE, (5.0, 1.0)]

    _, robot, agent = _setup()
    plan = _mcp_plan(robot, agent, task)
    assert plan["can_proceed"] is True
    targets = [
        (s["parameters"]["x"], s["parameters"]["y"])
        for s in plan["steps"] if s["skill_id"].startswith("navigate_to")
    ]
    assert targets == [HERE, (5.0, 1.0)]


@pytest.mark.parametrize("task", NOT_CLEARLY)
def test_a_place_that_may_be_the_pick_up_is_refused(task):
    adapter, robot, agent = _setup()
    assert agent.execute(task, robot).status == TaskStatus.FAILED
    assert "not clear that it is the drop-off" in agent.last_refusal
    assert adapter.drives == []

    plan = _mcp_plan(robot, agent, task)
    assert plan["can_proceed"] is False
    assert "not clear that it is the drop-off" in plan["reason"]


@pytest.mark.parametrize(
    "said", ["deliver to (5, 1)", "deliver from (1, 1) to (5, 1)", "pick up the box at (1, 2)"]
)
def test_every_wording_the_refusal_offers_is_planned(said):
    _, robot, agent = _setup()
    agent.plan("pick up the package at (5, 1)", robot)
    assert f"'{said}'" in agent.last_refusal
    assert len(agent.plan(said, robot)) > 0


@pytest.mark.parametrize("task", ["deliver to (5, 1)", "deliver to (0, 0)"])
def test_no_readable_position_is_refused_not_guessed(task):
    adapter, robot, agent = _setup(position=(float("nan"), float("nan")))
    assert len(agent.plan(task, robot)) == 0
    assert "where to pick up is not known" in agent.last_refusal
    assert adapter.drives == []


def test_a_fleet_has_no_one_position_to_pick_up_from():
    bus = SwarmBus()
    adapters = [Recorder("a"), Recorder("b")]
    for a in adapters:
        bus.register(Robot(f"mock://{a.robot_name}", a))
    agent = Agent(provider="rule")
    fleet = SwarmCoordinator(bus)
    fleet.split_task("deliver package to (3, 2)", agent)
    assert "where to pick up is not known" in agent.last_refusal
    assert fleet.split_task("deliver package from (1, 1) to (3, 2)", agent)


def test_a_pattern_of_your_own_sees_the_task_as_written():
    _, robot, _ = _setup()
    agent = Agent(provider="rule")
    agent._provider = RuleBasedProvider(patterns=[(r"^deliver", "report_status")])
    [step] = agent.plan("deliver to (5, 1)", robot).get_execution_order()
    assert step.skill_id.startswith("report_status")


def test_the_python_api_reads_x_and_y_like_the_server():
    adapter, robot, agent = _setup()
    assert agent.execute("go to x=2 y=3", robot).status == TaskStatus.COMPLETED
    assert adapter.drives == [(2.0, 3.0)]
