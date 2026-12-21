"""LLMProvider.stream_plan() yields each step once its JSON object is whole.

It looked for a JSON object with no braces inside it, and every step holds a
"parameters" object, so a streamed plan yielded nothing and raised nothing.
"""

from __future__ import annotations

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from apyrobo.core.robot import Robot
from apyrobo.skills.agent import Agent, LLMProvider

STEPS = [
    {"skill_id": "navigate_to", "parameters": {"x": 1.0, "y": 2.0}},
    {"skill_id": "report_status", "parameters": {"note": "done {ok}"}},
    {"skill_id": "stop", "parameters": {}},
]


def _chunk(content, finish_reason=None):
    delta = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)])


@pytest.fixture
def streaming_litellm(monkeypatch):
    """Streams the queued text one character at a time."""
    module = ModuleType("litellm")
    module.text = ""

    def completion(**kwargs):
        assert kwargs.get("stream") is True
        chunks = [_chunk(c) for c in module.text]
        return iter(chunks + [_chunk(None, "stop")])

    module.completion = completion
    module.exceptions = SimpleNamespace(BadRequestError=Exception)
    monkeypatch.setitem(sys.modules, "litellm", module)
    return module


def test_yields_every_step_with_its_parameters(streaming_litellm):
    streaming_litellm.text = json.dumps(STEPS, indent=2)
    assert list(LLMProvider("m").stream_plan("t", [], [])) == STEPS


def test_a_fenced_answer_still_yields_its_steps(streaming_litellm):
    streaming_litellm.text = "Here is the plan:\n```json\n" + json.dumps(STEPS) + "\n```"
    assert list(LLMProvider("m").stream_plan("t", [], [])) == STEPS


def test_a_step_comes_out_before_the_stream_ends(monkeypatch):
    module = ModuleType("litellm")
    first, rest = json.dumps(STEPS[0]), json.dumps(STEPS[1:])[1:]
    sent: list[str] = []

    def completion(**kwargs):
        for part in ["[", first, ", ", rest]:
            sent.append(part)
            yield _chunk(part)
        yield _chunk(None, "stop")

    module.completion = completion
    module.exceptions = SimpleNamespace(BadRequestError=Exception)
    monkeypatch.setitem(sys.modules, "litellm", module)
    stream = LLMProvider("m").stream_plan("t", [], [])
    assert next(stream) == STEPS[0]
    assert len(sent) == 2  # the rest of the plan has not been streamed yet
    assert list(stream) == STEPS[1:]


def test_agent_stream_plan_with_urgency(streaming_litellm):
    streaming_litellm.text = json.dumps(STEPS[:1])
    robot = Robot.discover("mock://turtlebot4")
    agent = Agent(provider="llm", model="m")
    assert list(agent.stream_plan("go to (1, 2)", robot, urgency="high")) == STEPS[:1]
