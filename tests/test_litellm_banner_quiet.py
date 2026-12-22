"""A failed LLM call prints APYROBO's warning, not litellm's help banner.

litellm prints "Give Feedback / Get Help" and a "LiteLLM.Info" line on every
failed call unless ``litellm.suppress_debug_info`` is set. apyrobo sets it
where it imports litellm, except at DEBUG (``apyrobo -v``) or with LITELLM_LOG.
"""

from __future__ import annotations

import logging
import sys
import types

import pytest

from apyrobo.llm_models import quiet_litellm


@pytest.fixture
def fake_litellm(monkeypatch):
    """A stand-in litellm whose completion() fails like a wrong API key."""
    mod = types.ModuleType("litellm")
    mod.suppress_debug_info = False
    calls: list[bool] = []

    def completion(**kwargs):
        calls.append(mod.suppress_debug_info)
        raise RuntimeError("AuthenticationError: Incorrect API key provided")

    mod.completion = completion
    mod.calls = calls
    monkeypatch.setitem(sys.modules, "litellm", mod)
    monkeypatch.delenv("LITELLM_LOG", raising=False)
    log = logging.getLogger("apyrobo")
    before = log.level
    log.setLevel(logging.WARNING)
    yield mod
    log.setLevel(before)


def test_quiet_litellm_sets_suppress_debug_info(fake_litellm):
    assert quiet_litellm(fake_litellm) is fake_litellm
    assert fake_litellm.suppress_debug_info is True


def test_banner_stays_when_apyrobo_logs_at_debug(fake_litellm):
    logging.getLogger("apyrobo").setLevel(logging.DEBUG)
    quiet_litellm(fake_litellm)
    assert fake_litellm.suppress_debug_info is False


def test_banner_stays_when_litellm_log_is_set(fake_litellm, monkeypatch):
    monkeypatch.setenv("LITELLM_LOG", "DEBUG")
    quiet_litellm(fake_litellm)
    assert fake_litellm.suppress_debug_info is False


@pytest.mark.parametrize("provider", ["llm", "tool_calling"])
def test_agent_plan_quiets_litellm_before_the_call(fake_litellm, provider):
    from apyrobo import Agent, Robot

    robot = Robot.discover("mock://banner")
    agent = Agent(provider=provider, model="gpt-6-luna")
    agent.plan("go to (1, 2)", robot)  # falls back to the rule planner

    assert fake_litellm.calls, "the LLM provider never called litellm"
    assert all(fake_litellm.calls), "litellm was called with its banner on"


def test_multi_turn_llm_call_quiets_litellm(fake_litellm):
    from apyrobo.agents.multiturn import MultiTurnAgent

    agent = MultiTurnAgent.__new__(MultiTurnAgent)
    agent.model = "gpt-6-luna"
    agent._call_llm([{"role": "user", "content": "go to (1, 2)"}], None)
    assert fake_litellm.calls == [True]
