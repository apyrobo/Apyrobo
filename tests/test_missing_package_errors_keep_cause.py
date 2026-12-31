"""A missing optional package raises a RuntimeError that keeps the ImportError.

Each of these places turns an ImportError into a RuntimeError with an install
hint. The hint stays the same; the original ImportError is chained as
__cause__ so a traceback also says why the import failed.
"""

from __future__ import annotations

import sys

import pytest

from apyrobo import dashboard
from apyrobo.persistence import RedisStateStore
from apyrobo.skills.agent import LLMProvider, ToolCallingProvider


def missing(monkeypatch, name: str) -> None:
    # None in sys.modules makes `import name` raise ImportError, installed or not.
    monkeypatch.setitem(sys.modules, name, None)


def assert_chained(info: pytest.ExceptionInfo, message: str) -> None:
    assert str(info.value) == message
    assert isinstance(info.value.__cause__, ImportError)


LITELLM_HINT = "Install it with: pip install 'apyrobo[llm]'"


def test_llm_provider_plan(monkeypatch) -> None:
    missing(monkeypatch, "litellm")
    with pytest.raises(RuntimeError) as info:
        LLMProvider().plan("go to the dock", [], [])
    assert_chained(info, "litellm is required for LLMProvider. " + LITELLM_HINT)


def test_llm_provider_stream_plan(monkeypatch) -> None:
    missing(monkeypatch, "litellm")
    with pytest.raises(RuntimeError) as info:
        list(LLMProvider().stream_plan("go to the dock", [], []))
    assert_chained(info, "litellm is required for streaming. " + LITELLM_HINT)


def test_tool_calling_provider_plan(monkeypatch) -> None:
    missing(monkeypatch, "litellm")
    with pytest.raises(RuntimeError) as info:
        ToolCallingProvider().plan("go to the dock", [], [])
    assert_chained(info, "litellm is required for ToolCallingProvider. " + LITELLM_HINT)


def test_robot_dashboard_fastapi_app(monkeypatch) -> None:
    missing(monkeypatch, "fastapi")
    board = dashboard.RobotDashboard.__new__(dashboard.RobotDashboard)
    with pytest.raises(RuntimeError) as info:
        board.create_fastapi_app()
    assert_chained(
        info,
        "fastapi is required for the dashboard.\n"
        "Install with: pip install 'apyrobo[dashboard]'",
    )


def test_create_app(monkeypatch) -> None:
    missing(monkeypatch, "fastapi")
    with pytest.raises(RuntimeError) as info:
        dashboard.create_app()
    assert_chained(
        info, "fastapi is required for the dashboard. Install with: pip install fastapi"
    )


def test_redis_state_store(monkeypatch) -> None:
    missing(monkeypatch, "redis")
    with pytest.raises(RuntimeError) as info:
        RedisStateStore()
    assert_chained(
        info,
        "redis package required for RedisStateStore. Install with: pip install redis",
    )
