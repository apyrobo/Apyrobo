"""A multi_turn question with nobody to answer it is not an LLM failure.

Agent(provider="multi_turn") wraps the rule planner by default and raises
ClarificationNeeded for a vague task. plan(), the CLI and the MCP server have
nobody to ask, so the rule planner plans instead. That used to be logged as
"LLM provider failed (Where should I go?)" and the refusal ended with "The LLM
planner failed (...); fix that error", though no LLM was involved and there
was no error to fix. The CLI's provider table also called multi_turn an LLM.
"""

from __future__ import annotations

import logging
import sys

import pytest

from apyrobo import cli
from apyrobo.core.robot import Robot
from apyrobo.skills.agent import Agent, fallback_hint

AGENT_LOGGER = "apyrobo.skills.agent"


def _agent_warnings(caplog) -> list[str]:
    return [
        r.getMessage() for r in caplog.records
        if r.name == AGENT_LOGGER and r.levelno >= logging.WARNING
    ]


def test_question_is_not_called_an_llm_failure(caplog):
    caplog.set_level(logging.WARNING)
    agent = Agent(provider="multi_turn")
    agent.plan("go somewhere", Robot.discover("mock://x"))
    warnings = " ".join(_agent_warnings(caplog))
    assert "LLM provider failed" not in warnings
    assert "asked a question (Where should I go?)" in warnings
    assert agent.fallback_reason is None
    assert agent.unanswered_question == "Where should I go?"


def test_refusal_names_the_question_not_an_llm():
    agent = Agent(provider="multi_turn")
    agent.plan("go somewhere", Robot.discover("mock://x"))
    refusal = agent.last_refusal or ""
    assert "Where should I go?" in refusal
    assert "put the answer in the task" in refusal
    assert "LLM planner failed" not in refusal
    assert 'Agent(provider="llm")' not in refusal


def test_clear_task_after_a_question_clears_it():
    agent = Agent(provider="multi_turn")
    robot = Robot.discover("mock://x")
    agent.plan("go somewhere", robot)
    graph = agent.plan("go to (1, 2)", robot)
    assert len(graph.skills) == 1
    assert agent.unanswered_question is None
    assert agent.last_refusal is None
    assert fallback_hint(agent) is None


def test_llm_failure_still_named_as_one():
    class _Agent:
        fallback_reason = "AuthenticationError: invalid x-api-key"
        unanswered_question = None

    hint = fallback_hint(_Agent())
    assert hint is not None
    assert hint.startswith("The LLM planner failed (AuthenticationError")


def test_cli_plan_names_the_question(monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv",
        ["apyrobo", "plan", "go somewhere", "--robot", "mock://x", "--provider", "multi_turn"],
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    captured = capsys.readouterr()
    assert exc.value.code == 1
    assert "Where should I go?" in captured.out
    assert "LLM" not in captured.out + captured.err


def test_cli_provider_table_does_not_call_multi_turn_an_llm():
    line = next(
        ln for ln in cli._PROVIDER_TABLE.splitlines() if ln.strip().startswith("multi_turn")
    )
    assert "LLM" not in line
    assert "no API key" in line
