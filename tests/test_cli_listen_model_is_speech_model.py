"""`apyrobo listen --model` picks the speech model, never the LLM.

`listen --model` is documented as the Whisper size (or a Piper model path),
but it was also passed to the planner, so `apyrobo listen --provider claude
--model small` planned with an LLM called "small" and fell back to the rule
planner after the LLM call failed.
"""

from __future__ import annotations

import sys

import pytest

import apyrobo.voice as voice
from apyrobo import cli
from apyrobo.llm_models import DEFAULT_ANTHROPIC_MODEL


@pytest.fixture
def recorded(monkeypatch):
    """Record the Agent and Whisper adapter kwargs; hear one fixed command."""
    seen: dict[str, dict] = {}
    real_agent = cli.Agent

    def fake_agent(*args, **kwargs):
        seen["agent"] = kwargs
        return real_agent(provider="rule")

    class FakeWhisper(voice.MockVoiceAdapter):
        def __init__(self, **kwargs):
            seen["whisper"] = kwargs
            super().__init__(listen_responses=["go to (1, 2)"])

    monkeypatch.setattr(cli, "Agent", fake_agent)
    monkeypatch.setattr(voice, "WhisperVoiceAdapter", FakeWhisper)
    return seen


def _listen(monkeypatch, *flags: str) -> None:
    monkeypatch.setattr(
        sys, "argv",
        ["apyrobo", "listen", "--robot", "mock://turtlebot4", "--adapter", "whisper",
         *flags],
    )
    cli.main()


def test_model_goes_to_whisper_not_to_the_llm(monkeypatch, capsys, recorded):
    _listen(monkeypatch, "--provider", "claude", "--model", "small")
    assert recorded["whisper"] == {"model": "small"}
    assert recorded["agent"] == {"provider": "llm", "model": DEFAULT_ANTHROPIC_MODEL}
    assert "Plan: 1 skill(s)" in capsys.readouterr().out


def test_model_with_rule_provider_is_not_passed_to_the_agent(monkeypatch, recorded):
    _listen(monkeypatch, "--model", "medium")
    assert recorded["whisper"] == {"model": "medium"}
    assert recorded["agent"] == {"provider": "rule"}


def test_without_model_whisper_uses_base(monkeypatch, recorded):
    _listen(monkeypatch, "--provider", "rule")
    assert recorded["whisper"] == {"model": "base"}
    assert recorded["agent"] == {"provider": "rule"}


def test_help_says_model_is_not_the_llm(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["apyrobo", "listen", "--help"])
    with pytest.raises(SystemExit):
        cli.main()
    out = " ".join(capsys.readouterr().out.split())
    assert "Not the LLM" in out
