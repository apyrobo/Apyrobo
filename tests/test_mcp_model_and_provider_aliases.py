"""apyrobo mcp takes --model and the provider aliases apyrobo plan takes.

``apyrobo mcp --provider llm`` always planned with OpenAI's default model and
had no --model, and ``--provider claude`` was refused as unknown, so an
Anthropic-only user could not plan with Claude from the MCP server at all.
No model is called here: litellm is only reported as installed.
"""

from __future__ import annotations

import importlib.util
import sys
from argparse import Namespace

import pytest

from apyrobo import cli, mcp_server
from apyrobo.llm_models import DEFAULT_ANTHROPIC_MODEL, DEFAULT_OPENAI_MODEL, model_not_found
from apyrobo.mcp_clients import _extras, _merged_flags, server_args
from apyrobo.mcp_server import build_server


@pytest.fixture
def litellm_installed(monkeypatch):
    real = importlib.util.find_spec
    monkeypatch.setattr(
        "apyrobo.mcp_server.importlib.util.find_spec",
        lambda name, *rest, **kw: object() if name == "litellm" else real(name, *rest, **kw),
    )


@pytest.mark.parametrize("alias", ["claude", "anthropic", "Claude"])
def test_claude_plans_with_the_anthropic_default(litellm_installed, alias):
    server = build_server("mock://turtlebot4", provider=alias)
    assert server.toolbox.agent.provider.model == DEFAULT_ANTHROPIC_MODEL


def test_openai_alias_and_plain_llm_keep_the_openai_default(litellm_installed):
    for provider in ("openai", "llm"):
        server = build_server("mock://turtlebot4", provider=provider)
        assert server.toolbox.agent.provider.model == DEFAULT_OPENAI_MODEL


@pytest.mark.parametrize("provider", ["llm", "claude", "tool_calling"])
def test_model_reaches_the_planner(litellm_installed, provider):
    server = build_server("mock://turtlebot4", provider=provider, model="my-own-model")
    assert server.toolbox.agent.provider.model == "my-own-model"


@pytest.mark.parametrize("provider", ["rule", "multi_turn"])
def test_model_without_an_llm_provider_says_what_it_needs(provider):
    with pytest.raises(ValueError) as info:
        build_server("mock://turtlebot4", provider=provider, model="my-own-model")
    message = str(info.value)
    assert "--model needs an LLM provider" in message
    assert "--provider llm --model my-own-model" in message


def test_cmd_mcp_passes_provider_and_model_on(monkeypatch, capsys):
    seen: dict = {}

    def fake_build_server(**kwargs):
        seen.update(kwargs)
        raise ValueError("stopped by the test")

    monkeypatch.setattr(mcp_server, "build_server", fake_build_server)
    monkeypatch.setattr(sys, "argv", ["apyrobo", "mcp", "--provider", "claude",
                                      "--model", "my-own-model"])
    with pytest.raises(SystemExit) as info:
        cli.main()
    assert info.value.code == 1
    assert seen["provider"] == "claude"
    assert seen["model"] == "my-own-model"
    assert "stopped by the test" in capsys.readouterr().err


def test_config_line_carries_the_alias_and_model():
    flags = server_args(provider="claude", model="my-own-model")
    assert flags == ["--provider", "claude", "--model", "my-own-model"]
    assert _extras(flags) == ["llm"]


def test_config_refuses_a_model_the_server_would_refuse():
    with pytest.raises(ValueError, match="--model needs an LLM provider"):
        server_args(model="my-own-model")
    with pytest.raises(ValueError, match="--model is empty"):
        server_args(provider="llm", model=" ")


def test_model_given_on_either_side_of_config():
    before = Namespace(model="before-model", cfg_model=None)
    assert _merged_flags(before)["model"] == "before-model"
    both = Namespace(model="before-model", cfg_model="after-model")
    assert _merged_flags(both)["model"] == "after-model"


def test_model_not_found_names_the_mcp_server():
    message = model_not_found(RuntimeError("model_not_found"), "gone-model")
    assert message is not None
    assert "apyrobo plan, execute and mcp" in message
