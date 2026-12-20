"""The models apyrobo picks by itself are current, and a user's own choice stays.

Vendors switch models off. A default that is gone fails on every call, and the
rule planner answers in its place, so a retired name must not come back.
"""

from __future__ import annotations

import importlib.util
import inspect
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from apyrobo.agents.multiturn import MultiTurnAgent
from apyrobo.agents.tool_agent import ToolCallingAgent
from apyrobo.cli import _PROVIDER_TABLE, _resolve_provider
from apyrobo.inference.vlm import LiteLLMVLMAdapter
from apyrobo.llm_models import (
    DEFAULT_ANTHROPIC_MODEL,
    DEFAULT_MAX_TOKENS,
    DEFAULT_OPENAI_MODEL,
)
from apyrobo.mcp_server import build_server
from apyrobo.skills.agent import Agent

ROOT = Path(__file__).resolve().parent.parent

# Switched off, or with a date: gpt-4o and gpt-4o-mini on 14 January 2027.
RETIRED = re.compile(
    r"claude-sonnet-4-20250514|claude-3|gpt-4o|gpt-4(?![\w.])|gpt-3\.5|gemini-pro"
)
# `--provider gpt-4` is an old short name for the OpenAI default, not a model.
ALIAS = '"gpt-4": ("llm", DEFAULT_OPENAI_MODEL)'


def _shipped_files() -> list[Path]:
    files = [ROOT / "README.md"]
    for folder in ("apyrobo", "config", "docs", "examples", "scripts"):
        for path in (ROOT / folder).rglob("*"):
            if path.suffix in {".py", ".md", ".yaml", ".yml", ".sh", ".json", ".toml"}:
                files.append(path)
    return files


def test_no_retired_model_name_in_code_or_docs():
    files = _shipped_files()
    assert len(files) > 100
    found = [
        f"{path.relative_to(ROOT)}:{number}: {line.strip()}"
        for path in files
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if RETIRED.search(line.replace(ALIAS, ""))
    ]
    assert found == []


@pytest.mark.parametrize(
    "line", ['model="gpt-4"', "gpt-4o-mini", "claude-sonnet-4-20250514", "claude-3-opus"]
)
def test_the_check_finds_a_retired_name(line):
    assert RETIRED.search(line)


@pytest.mark.parametrize("line", ["gpt-4.1", "gpt-6-luna", "claude-sonnet-4-6", "gpt-45"])
def test_the_check_leaves_other_names_alone(line):
    assert not RETIRED.search(line)


@pytest.mark.parametrize(
    ("alias", "model"),
    [
        ("anthropic", DEFAULT_ANTHROPIC_MODEL),
        ("claude", DEFAULT_ANTHROPIC_MODEL),
        ("openai", DEFAULT_OPENAI_MODEL),
        ("gpt", DEFAULT_OPENAI_MODEL),
        ("gpt4", DEFAULT_OPENAI_MODEL),
        ("gpt-4", DEFAULT_OPENAI_MODEL),
    ],
)
def test_the_short_names_of_the_cli(alias, model):
    assert _resolve_provider(alias) == ("llm", model)
    assert _resolve_provider(alias, "my-own-model") == ("llm", "my-own-model")


def test_the_table_the_cli_prints_names_the_defaults():
    assert f"claude              llm --model {DEFAULT_ANTHROPIC_MODEL}\n" in _PROVIDER_TABLE
    assert f"openai              llm --model {DEFAULT_OPENAI_MODEL}\n" in _PROVIDER_TABLE


def test_every_default_is_the_same_model():
    for provider in ("llm", "tool_calling"):
        assert Agent(provider=provider).provider.model == DEFAULT_OPENAI_MODEL
        assert Agent(provider=provider, model="gpt-4o").provider.model == "gpt-4o"
    for cls in (ToolCallingAgent, MultiTurnAgent, LiteLLMVLMAdapter):
        assert inspect.signature(cls).parameters["model"].default == DEFAULT_OPENAI_MODEL


def test_the_mcp_docs_name_the_model_the_server_plans_with(monkeypatch):
    # build_server() only asks whether litellm is installed; nothing is called.
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec",
        lambda name, *rest: object() if name == "litellm" else find_spec(name, *rest),
    )
    server = build_server("mock://turtlebot4", provider="llm")
    assert server.toolbox.agent.provider.model == DEFAULT_OPENAI_MODEL
    [row] = [
        line for line in (ROOT / "docs/mcp.md").read_text(encoding="utf-8").splitlines()
        if line.startswith("| `--provider` |")
    ]
    assert f"`{DEFAULT_OPENAI_MODEL}`" in row


@pytest.fixture
def calls(monkeypatch):
    """Stands in for litellm and records what it is asked."""
    seen: list[dict] = []

    def completion(**kwargs):
        seen.append(kwargs)
        message = SimpleNamespace(content="pong", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

    module = ModuleType("litellm")
    module.completion = completion
    monkeypatch.setitem(sys.modules, "litellm", module)
    return seen


def test_the_default_model_gets_room_to_think(calls):
    assert MultiTurnAgent().chat("hello") == "pong"
    assert LiteLLMVLMAdapter().describe_scene(b"image") == "pong"
    assert [(c["model"], c["max_tokens"]) for c in calls] == (
        [(DEFAULT_OPENAI_MODEL, DEFAULT_MAX_TOKENS)] * 2
    )


@pytest.mark.parametrize("chosen", [None, "ollama/llama3"])
def test_preflight_asks_the_model_the_agent_would_use(calls, monkeypatch, chosen):
    from apyrobo.config import ApyroboConfig

    agent = {"provider": "llm", **({"model": chosen} if chosen else {})}
    monkeypatch.setattr(
        ApyroboConfig, "from_env", classmethod(lambda cls: cls({"agent": agent}))
    )
    spec = importlib.util.spec_from_file_location("preflight", ROOT / "scripts/preflight.py")
    preflight = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preflight)
    assert preflight.check_llm_if_configured() is True
    assert [c["model"] for c in calls] == [chosen or DEFAULT_OPENAI_MODEL]


def test_litellm_knows_the_defaults(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")  # no download on import
    litellm = pytest.importorskip("litellm")
    for model in (DEFAULT_ANTHROPIC_MODEL, DEFAULT_OPENAI_MODEL):
        assert litellm.model_cost[model]["supports_function_calling"]
        assert litellm.model_cost[model]["supports_vision"]
