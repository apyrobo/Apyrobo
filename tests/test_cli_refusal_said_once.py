"""`apyrobo plan` and `apyrobo execute` say a refusal once.

Before, one refused task printed the planner's two warnings ("no matching
pattern ... returning status", "task not planned: ...", one of them twice)
and then the command's own message. The warnings now show only with -v.
"""

from __future__ import annotations

import logging
import sys

import pytest

from apyrobo import cli

AGENT_LOGGER = "apyrobo.skills.agent"


def _run(monkeypatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["apyrobo", *argv])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    return exc.value.code


def _agent_warnings(caplog) -> list[str]:
    return [
        r.getMessage() for r in caplog.records
        if r.name == AGENT_LOGGER and r.levelno >= logging.WARNING
    ]


@pytest.mark.parametrize("command", ["plan", "execute"])
@pytest.mark.parametrize("task", ["head to the kitchen", "pretend to go to (1, 1)"])
def test_refusal_is_printed_once(monkeypatch, capsys, caplog, command, task):
    caplog.set_level(logging.WARNING)
    code = _run(monkeypatch, command, task, "--robot", "mock://x")
    out = capsys.readouterr().out
    assert code == 1
    assert out.count("Not planned:") == 1
    assert _agent_warnings(caplog) == []


@pytest.mark.parametrize("command", ["plan", "execute"])
def test_verbose_after_the_command_shows_the_warnings(monkeypatch, capsys, caplog, command):
    caplog.set_level(logging.WARNING)
    code = _run(monkeypatch, command, "head to the kitchen", "--robot", "mock://x", "--verbose")
    assert code == 1
    warnings = _agent_warnings(caplog)
    assert any("no matching pattern" in w for w in warnings), warnings
    assert any("task not planned" in w for w in warnings), warnings


def test_verbose_before_the_command_still_works(monkeypatch, capsys, caplog):
    caplog.set_level(logging.WARNING)
    code = _run(monkeypatch, "-v", "execute", "head to the kitchen", "--robot", "mock://x")
    assert code == 1
    assert any("task not planned" in w for w in _agent_warnings(caplog))


def test_planned_task_still_runs(monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv", ["apyrobo", "execute", "go to (1, 1)", "--robot", "mock://x"]
    )
    cli.main()
    assert "Result: completed" in capsys.readouterr().out


def test_python_callers_keep_the_warning(caplog):
    """Only the CLI drops the lines: Agent used from Python still warns."""
    from apyrobo.core.robot import Robot
    from apyrobo.skills.agent import Agent

    caplog.set_level(logging.WARNING)
    Agent(provider="rule").plan("head to the kitchen", Robot.discover("mock://x"))
    assert any("task not planned" in w for w in _agent_warnings(caplog))


def test_other_agent_warnings_pass(caplog):
    """The LLM fallback warning tells a user the LLM did not plan; it stays."""
    caplog.set_level(logging.WARNING)
    log = logging.getLogger(AGENT_LOGGER)
    args = cli.argparse.Namespace()
    with cli._refusal_said_once(args):
        log.warning(
            "Agent: LLM provider failed (%s), falling back to rule-based (degraded mode)",
            "boom",
        )
        log.warning("Agent: task not planned: %s", "no")
    assert _agent_warnings(caplog) == [
        "Agent: LLM provider failed (boom), falling back to rule-based (degraded mode)"
    ]
    log.warning("Agent: task not planned: %s", "after")
    assert _agent_warnings(caplog)[-1] == "Agent: task not planned: after"
