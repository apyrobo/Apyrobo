"""`apyrobo plan` and `apyrobo execute` take --model.

Both took --provider llm but no --model, so the CLI always planned with the
default OpenAI model; someone with only an Anthropic key could not use it,
and the provider table's "llm --model ..." rows named a flag these commands
refused. --model now reaches Agent(model=...), wins over --profile, and is an
error with a provider that plans without a model, instead of being ignored.
"""

from __future__ import annotations

import sys

import pytest

from apyrobo import cli
from apyrobo.llm_models import DEFAULT_ANTHROPIC_MODEL
from apyrobo.profiles import ProfileRegistry


class _StopError(Exception):
    """Raised by the fake Agent so the command ends before planning."""


def _capture_agent_kwargs(monkeypatch) -> list[dict]:
    seen: list[dict] = []

    def fake_agent(**kwargs):
        seen.append(kwargs)
        raise _StopError

    monkeypatch.setattr(cli, "Agent", fake_agent)
    return seen


def _run(monkeypatch, *argv: str):
    monkeypatch.setattr(sys, "argv", ["apyrobo", *argv])
    cli.main()


@pytest.mark.parametrize("command", ["plan", "execute"])
@pytest.mark.parametrize("provider", ["llm", "tool_calling"])
def test_model_reaches_the_agent(monkeypatch, command, provider):
    seen = _capture_agent_kwargs(monkeypatch)
    with pytest.raises(_StopError):
        _run(monkeypatch, command, "go to (1, 2)", "--robot", "mock://x",
             "--provider", provider, "--model", DEFAULT_ANTHROPIC_MODEL)
    assert seen == [{"provider": provider, "model": DEFAULT_ANTHROPIC_MODEL}]


@pytest.mark.parametrize("command", ["plan", "execute"])
def test_model_wins_over_profile(monkeypatch, command):
    seen = _capture_agent_kwargs(monkeypatch)
    profile = ProfileRegistry().names()[0]
    with pytest.raises(_StopError):
        _run(monkeypatch, command, "go to (1, 2)", "--robot", "mock://x",
             "--provider", "llm", "--profile", profile, "--model", "my-model")
    assert seen == [{"provider": "llm", "model": "my-model"}]


@pytest.mark.parametrize("command", ["plan", "execute"])
def test_model_wins_over_a_provider_alias(monkeypatch, command):
    seen = _capture_agent_kwargs(monkeypatch)
    with pytest.raises(_StopError):
        _run(monkeypatch, command, "go to (1, 2)", "--robot", "mock://x",
             "--provider", "openai", "--model", "my-model")
    assert seen == [{"provider": "llm", "model": "my-model"}]


@pytest.mark.parametrize("command", ["plan", "execute"])
@pytest.mark.parametrize("provider", ["rule", "multi_turn", "RULE"])
def test_model_with_a_modelless_provider_is_an_error(monkeypatch, capsys, command, provider):
    seen = _capture_agent_kwargs(monkeypatch)
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, command, "go to (1, 2)", "--robot", "mock://x",
             "--provider", provider, "--model", DEFAULT_ANTHROPIC_MODEL)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--model needs an LLM provider" in err
    assert f"--provider llm --model {DEFAULT_ANTHROPIC_MODEL}" in err
    assert seen == []


@pytest.mark.parametrize("command", ["plan", "execute"])
def test_model_without_provider_is_an_error_not_ignored(monkeypatch, capsys, command):
    """--provider defaults to rule, so --model alone must not look like it worked."""
    seen = _capture_agent_kwargs(monkeypatch)
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, command, "go to (1, 2)", "--robot", "mock://x",
             "--model", DEFAULT_ANTHROPIC_MODEL)
    assert exc.value.code == 2
    assert seen == []


@pytest.mark.parametrize("command", ["plan", "execute"])
def test_profile_model_is_not_passed_to_multi_turn(monkeypatch, command):
    """multi_turn's planner takes no model: a profile used to crash it with TypeError."""
    seen = _capture_agent_kwargs(monkeypatch)
    profile = ProfileRegistry().names()[0]
    with pytest.raises(_StopError):
        _run(monkeypatch, command, "go to (1, 2)", "--robot", "mock://x",
             "--provider", "multi_turn", "--profile", profile)
    assert seen == [{"provider": "multi_turn"}]


@pytest.mark.parametrize("command", ["plan", "execute"])
def test_help_names_model(monkeypatch, capsys, command):
    with pytest.raises(SystemExit):
        _run(monkeypatch, command, "--help")
    out = capsys.readouterr().out
    assert "--model MODEL" in out
    assert DEFAULT_ANTHROPIC_MODEL in out


def test_real_multi_turn_with_profile_plans(monkeypatch, capsys):
    """End to end, no fake Agent: multi_turn plus --profile plans instead of a traceback."""
    profile = ProfileRegistry().names()[0]
    _run(monkeypatch, "plan", "go to (1, 2)", "--robot", "mock://x",
         "--provider", "multi_turn", "--profile", profile)
    assert "navigate_to" in capsys.readouterr().out
