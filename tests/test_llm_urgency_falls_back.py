"""A failing LLM falls back to the rule planner with urgency= as without it.

LLMProvider.plan() takes no urgency, so Agent.plan() used to call it, get a
TypeError, and call it again inside ``except TypeError``. When the LLM then
failed (wrong key, no network), that second call raised past the fallback, so
``agent.execute(task, robot, urgency="high")`` ended in the LLM's exception
while the same call without urgency planned with the rule planner.
"""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

from apyrobo.core.robot import Robot
from apyrobo.core.schemas import TaskStatus
from apyrobo.skills.agent import Agent, AgentProvider, _takes_keyword


@pytest.fixture
def failing_litellm(monkeypatch):
    """Stands in for litellm: every call fails as a wrong API key does."""
    module = ModuleType("litellm")

    class AuthenticationError(Exception):
        pass

    def completion(**kwargs):
        module.calls.append(kwargs)
        raise AuthenticationError("invalid x-api-key")

    module.calls = []
    module.exceptions = SimpleNamespace(
        AuthenticationError=AuthenticationError, BadRequestError=AuthenticationError,
    )
    module.completion = completion
    monkeypatch.setitem(sys.modules, "litellm", module)
    return module


@pytest.mark.parametrize("urgency", [None, "high", "normal", "low"])
def test_execute_falls_back_with_any_urgency(failing_litellm, urgency):
    robot = Robot.discover("mock://turtlebot4")
    agent = Agent(provider="llm", model="claude-sonnet-5-5")
    result = agent.execute("go to (1, 2)", robot, urgency=urgency)
    assert failing_litellm.calls, "the LLM was never asked"
    assert result.status == TaskStatus.COMPLETED
    assert "invalid x-api-key" in (agent.fallback_reason or "")


def test_plan_with_urgency_names_the_llm_error(failing_litellm):
    robot = Robot.discover("mock://turtlebot4")
    agent = Agent(provider="llm", model="claude-sonnet-5-5")
    graph = agent.plan("go to (1, 2)", robot, urgency="high")
    assert len(graph) == 1
    assert "invalid x-api-key" in (agent.fallback_reason or "")


class _UrgencyProvider(AgentProvider):
    def __init__(self) -> None:
        self.seen: list[object] = []

    def plan(self, task, available_skills, capabilities, urgency="normal"):
        self.seen.append(urgency)
        return [{"skill_id": "navigate_to", "parameters": {"x": 1.0, "y": 2.0}}]


def test_a_provider_that_takes_urgency_still_gets_it():
    robot = Robot.discover("mock://turtlebot4")
    agent = Agent(provider="rule")
    provider = _UrgencyProvider()
    agent._provider = provider
    agent.plan("go to (1, 2)", robot, urgency="high")
    assert provider.seen == ["high"]


class _BrokenProvider(AgentProvider):
    """Raises a TypeError of its own, unrelated to urgency."""

    def plan(self, task, available_skills, capabilities, **kwargs):
        raise TypeError("unsupported operand type(s)")


def test_a_type_error_inside_the_provider_falls_back():
    robot = Robot.discover("mock://turtlebot4")
    agent = Agent(provider="rule")
    agent._provider = _BrokenProvider()
    graph = agent.plan("go to (1, 2)", robot, urgency="high")
    assert len(graph) == 1
    assert "unsupported operand" in (agent.fallback_reason or "")


def test_takes_keyword():
    def plain(task, skills, caps):
        pass

    def named(task, skills, caps, urgency="normal"):
        pass

    def anything(task, skills, caps, **kwargs):
        pass

    assert not _takes_keyword(plain, "urgency")
    assert _takes_keyword(named, "urgency")
    assert _takes_keyword(anything, "urgency")
