"""A task refused after the LLM failed says the LLM failed.

When the LLM planner fails (a wrong API key, litellm missing, no network),
Agent.plan falls back to the rule planner. A task that planner did not
recognise ended with "For other tasks, use Agent(provider="llm")" (or "use
--provider llm" in the CLI), though the caller had asked for exactly that,
and the LLM's error was only in a log line.
"""

from __future__ import annotations

import contextlib
import sys

import pytest

from apyrobo import cli
from apyrobo.core.robot import Robot
from apyrobo.skills import agent as agent_module
from apyrobo.skills.agent import Agent, AgentProvider, fallback_hint

_KEY_ERROR = "AuthenticationError: Incorrect API key provided: sk-dummy"


class _FailingProvider(AgentProvider):
    def plan(self, task, available_skills, capabilities, **kwargs):
        raise RuntimeError(_KEY_ERROR)


def _failing_agent() -> Agent:
    agent = Agent(provider="rule")
    agent._provider = _FailingProvider()
    return agent


def test_python_refusal_names_the_llm_error():
    agent = _failing_agent()
    graph = agent.plan("scan the warehouse perimeter", Robot.discover("mock://x"))
    assert len(graph) == 0
    assert agent.fallback_reason == _KEY_ERROR
    assert "The LLM planner failed (" + _KEY_ERROR + ")" in agent.last_refusal
    assert "fix that error to plan other tasks" in agent.last_refusal
    assert 'use Agent(provider="llm")' not in agent.last_refusal


def test_execute_result_names_the_llm_error():
    result = _failing_agent().execute("scan the warehouse perimeter", Robot.discover("mock://x"))
    assert result.status.value == "failed"
    assert _KEY_ERROR in str(result.error)


def test_rule_agent_keeps_its_hint():
    agent = Agent(provider="rule")
    agent.plan("scan the warehouse perimeter", Robot.discover("mock://x"))
    assert agent.fallback_reason is None
    assert 'For other tasks, use Agent(provider="llm")' in agent.last_refusal


def test_a_plan_that_did_not_fall_back_clears_the_reason():
    agent = _failing_agent()
    robot = Robot.discover("mock://x")
    agent.plan("scan the warehouse perimeter", robot)
    assert agent.fallback_reason
    agent._provider = agent_module.RuleBasedProvider()
    agent.plan("go to (1, 2)", robot)
    assert agent.fallback_reason is None


def test_fallback_still_plans_what_the_rule_planner_knows():
    agent = _failing_agent()
    graph = agent.plan("go to (1, 2)", Robot.discover("mock://x"))
    assert len(graph) == 1
    assert agent.last_refusal is None


def test_hint_uses_the_first_line_and_stays_short():
    class _A:
        fallback_reason = "first line\nsecond line"

    assert fallback_hint(_A()).startswith("The LLM planner failed (first line)")
    _A.fallback_reason = "x" * 500
    assert len(fallback_hint(_A())) < 300
    _A.fallback_reason = None
    assert fallback_hint(_A()) is None


@pytest.mark.parametrize("command", ["plan", "execute"])
def test_cli_refusal_names_the_llm_error(monkeypatch, capsys, command):
    def _fail(self, task, available_skills, capabilities, **kwargs):
        raise RuntimeError(_KEY_ERROR)

    monkeypatch.setattr(agent_module.LLMProvider, "plan", _fail)
    monkeypatch.setattr(
        sys, "argv",
        ["apyrobo", command, "scan the warehouse perimeter", "--robot", "mock://x",
         "--provider", "llm"],
    )
    with contextlib.suppress(SystemExit):
        cli.main()
    out = capsys.readouterr().out
    assert "The LLM planner failed (" + _KEY_ERROR + ")" in out
    assert "use --provider llm" not in out


@pytest.mark.parametrize("command", ["plan", "execute"])
def test_cli_rule_provider_keeps_its_hint(monkeypatch, capsys, command):
    monkeypatch.setattr(
        sys, "argv",
        ["apyrobo", command, "scan the warehouse perimeter", "--robot", "mock://x"],
    )
    with contextlib.suppress(SystemExit):
        cli.main()
    out = capsys.readouterr().out
    assert "For other tasks, use --provider llm." in out
    assert "LLM planner failed" not in out
