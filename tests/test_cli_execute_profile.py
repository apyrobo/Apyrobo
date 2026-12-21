"""`apyrobo execute --profile NAME` plans with that profile's model.

The README shows `apyrobo execute ... --provider llm --profile workstation-gpu`
as the way to pick a model, but execute accepted --profile and ignored it,
so every profile planned with the default OpenAI model. plan already used
it. Both now share one helper, and an unknown profile name is an error
instead of a silent fall back to cpu-only.
"""

from __future__ import annotations

import sys

import pytest

from apyrobo import cli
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
@pytest.mark.parametrize("profile", ProfileRegistry().names())
def test_profile_picks_the_model(monkeypatch, command, profile):
    seen = _capture_agent_kwargs(monkeypatch)
    with pytest.raises(_StopError):
        _run(monkeypatch, command, "go to (1, 2)", "--robot", "mock://x",
             "--provider", "llm", "--profile", profile)
    assert seen == [{"provider": "llm", "model": ProfileRegistry().get(profile).litellm_model}]


@pytest.mark.parametrize("command", ["plan", "execute"])
def test_no_profile_leaves_the_model_to_the_agent(monkeypatch, command):
    seen = _capture_agent_kwargs(monkeypatch)
    with pytest.raises(_StopError):
        _run(monkeypatch, command, "go to (1, 2)", "--robot", "mock://x", "--provider", "llm")
    assert seen == [{"provider": "llm"}]


@pytest.mark.parametrize("command", ["plan", "execute"])
def test_provider_alias_model_still_wins_without_a_profile(monkeypatch, command):
    seen = _capture_agent_kwargs(monkeypatch)
    with pytest.raises(_StopError):
        _run(monkeypatch, command, "go to (1, 2)", "--robot", "mock://x", "--provider", "claude")
    provider, model = cli._resolve_provider("claude")
    assert seen == [{"provider": provider, "model": model}]


@pytest.mark.parametrize("command", ["plan", "execute"])
def test_unknown_profile_is_an_error(monkeypatch, capsys, command):
    seen = _capture_agent_kwargs(monkeypatch)
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, command, "go to (1, 2)", "--robot", "mock://x",
             "--provider", "llm", "--profile", "workstation-gpus")
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "unknown profile 'workstation-gpus'" in err
    assert "workstation-gpu" in err.split("Available:")[1]
    assert seen == []
