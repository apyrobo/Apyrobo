"""A model the provider does not know is named, with how to choose another.

Anthropic and OpenAI answer a retired or misspelled model name with a 404,
which litellm raises as NotFoundError carrying the provider's JSON. The
planner fell back to the rule planner with that JSON as the reason, so a user
whose default model had been switched off saw neither that the model may be
retired nor where to set another one. No real call is made here: litellm is a
fake module whose completion() raises the error each provider sends.
"""

from __future__ import annotations

import contextlib
import sys
from types import ModuleType, SimpleNamespace

import pytest

from apyrobo import cli
from apyrobo.agents.tool_agent import ToolCallingAgent
from apyrobo.core.robot import Robot
from apyrobo.llm_models import model_not_found
from apyrobo.skills.agent import Agent, LLMProvider, ToolCallingProvider, fallback_hint

ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"
OPENAI_MODEL = "gpt-4.1-mini"


class NotFoundError(Exception):
    """Shaped like litellm.exceptions.NotFoundError."""

    status_code = 404


ERRORS = {
    ANTHROPIC_MODEL: NotFoundError(
        'litellm.NotFoundError: AnthropicException - {"type":"error","error":'
        '{"type":"not_found_error","message":"model: claude-haiku-4-5-20251001"}}'
    ),
    OPENAI_MODEL: NotFoundError(
        "litellm.NotFoundError: OpenAIException - The model `gpt-4.1-mini` does "
        "not exist or you do not have access to it."
    ),
}


@pytest.fixture
def litellm_not_found(monkeypatch):
    module = ModuleType("litellm")
    module.calls = 0

    def completion(**kwargs):
        module.calls += 1
        raise ERRORS[kwargs["model"]]

    module.completion = completion
    module.exceptions = SimpleNamespace(BadRequestError=type("BadRequestError", (Exception,), {}))
    monkeypatch.setitem(sys.modules, "litellm", module)
    return module


def _first_line(text: str) -> str:
    return text.splitlines()[0]


@pytest.mark.parametrize("model", [ANTHROPIC_MODEL, OPENAI_MODEL])
def test_message_names_the_model_and_how_to_choose_another(model):
    message = model_not_found(ERRORS[model], model)
    first = _first_line(message)
    assert model in first
    assert "may be retired" in first
    assert "--model" in first and "Agent(model=...)" in first
    # The provider's own text stays, on the next line, for the log.
    assert str(ERRORS[model]) in message


def test_other_errors_are_left_alone():
    assert model_not_found(RuntimeError("AuthenticationError: Incorrect API key"), "m") is None
    assert model_not_found(TimeoutError("timed out"), "m") is None


@pytest.mark.parametrize("model", [ANTHROPIC_MODEL, OPENAI_MODEL])
def test_agent_refusal_says_the_model_may_be_retired(litellm_not_found, model):
    agent = Agent(provider="llm", model=model)
    graph = agent.plan("scan the warehouse perimeter", Robot.discover("mock://x"))
    assert len(graph) == 0
    assert _first_line(agent.fallback_reason).startswith(f"model {model} was not found")
    hint = fallback_hint(agent)
    assert "may be retired" in hint and "Agent(model=...)" in hint
    # Whole, not cut at fallback_hint's 200 characters.
    assert _first_line(agent.fallback_reason) in hint
    assert hint in agent.last_refusal


@pytest.mark.parametrize("model", [ANTHROPIC_MODEL, OPENAI_MODEL])
def test_stream_plan_raises_the_named_error(litellm_not_found, model):
    with pytest.raises(RuntimeError, match=f"model {model} was not found") as info:
        list(LLMProvider(model).stream_plan("t", [], []))
    assert info.value.__cause__ is ERRORS[model]


@pytest.mark.parametrize("model", [ANTHROPIC_MODEL, OPENAI_MODEL])
def test_tool_calling_provider_raises_the_named_error(litellm_not_found, model):
    with pytest.raises(RuntimeError, match="may be retired"):
        ToolCallingProvider(model).plan("t", [], [])
    # Not taken for a model without tool calling and asked again as text.
    assert litellm_not_found.calls == 1


@pytest.mark.parametrize("model", [ANTHROPIC_MODEL, OPENAI_MODEL])
def test_tool_calling_agent_answer_says_the_model_may_be_retired(litellm_not_found, model):
    answer = ToolCallingAgent(tools=[], model=model).run("go to the dock")
    assert answer.startswith(f"LLM call failed: model {model} was not found")
    assert "may be retired" in answer
    assert answer.endswith("No further tools were run.")


def test_cli_plan_says_the_model_may_be_retired(litellm_not_found, monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv",
        ["apyrobo", "plan", "scan the warehouse perimeter", "--robot", "mock://x",
         "--provider", "llm", "--model", ANTHROPIC_MODEL],
    )
    with contextlib.suppress(SystemExit):
        cli.main()
    out = capsys.readouterr().out
    assert f"model {ANTHROPIC_MODEL} was not found by its provider" in out
    assert "choose another with --model" in out
