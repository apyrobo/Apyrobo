"""ToolCallingAgent sends a thinking model's thinking blocks back.

Claude Sonnet 5.6 always thinks. When a turn calls a tool, Anthropic needs
that turn's thinking block in front of its tool_use on the next request.
Before the fix the loop re-sent only content and tool_calls, so litellm
sent a bare tool_use and the second call of the loop was rejected.
"""

from __future__ import annotations

import json
import sys
import types
from typing import Any

import pytest

from apyrobo.agents.tool_agent import SkillTool, ToolCallingAgent

THINKING = [{"type": "thinking", "thinking": "Move first.", "signature": "sig-1"}]


def _tools(calls: list[Any]) -> list[SkillTool]:
    return [
        SkillTool(
            name="navigate_to",
            description="Move robot to (x, y)",
            parameters={
                "type": "object",
                "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
                "required": ["x", "y"],
            },
            executor=lambda x, y: calls.append((x, y)) or "moved",
        )
    ]


def _ns(**kw: Any) -> types.SimpleNamespace:
    return types.SimpleNamespace(**kw)


def _fake_litellm(
    monkeypatch: pytest.MonkeyPatch, thinking: Any
) -> list[list[dict[str, Any]]]:
    sent: list[list[dict[str, Any]]] = []
    mod = types.ModuleType("litellm")

    def completion(**kw: Any) -> Any:
        sent.append([dict(m) for m in kw["messages"]])
        if len(sent) == 1:
            tc = _ns(
                id="call_1",
                function=_ns(name="navigate_to", arguments=json.dumps({"x": 1, "y": 2})),
            )
            msg = _ns(content="", tool_calls=[tc])
            if thinking is not None:
                msg.thinking_blocks = thinking
            return _ns(choices=[_ns(finish_reason="tool_calls", message=msg)])
        final = _ns(content="done", tool_calls=None)
        return _ns(choices=[_ns(finish_reason="stop", message=final)])

    mod.completion = completion  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "litellm", mod)
    return sent


def test_thinking_blocks_go_back_with_the_tool_call(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _fake_litellm(monkeypatch, THINKING)
    calls: list[Any] = []
    assert ToolCallingAgent(_tools(calls)).run("go to (1, 2)") == "done"
    assert calls == [(1, 2)]
    assistant = sent[1][1]
    assert assistant["role"] == "assistant"
    assert assistant["thinking_blocks"] == THINKING
    assert assistant["tool_calls"][0].function.name == "navigate_to"


@pytest.mark.parametrize("thinking", [None, []])
def test_no_thinking_blocks_key_for_models_that_do_not_think(
    monkeypatch: pytest.MonkeyPatch, thinking: Any
) -> None:
    sent = _fake_litellm(monkeypatch, thinking)
    assert ToolCallingAgent(_tools([])).run("go to (1, 2)") == "done"
    assert "thinking_blocks" not in sent[1][1]


def test_real_litellm_puts_thinking_before_tool_use(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real litellm Anthropic request, with HTTP answered locally."""
    litellm = pytest.importorskip("litellm")
    httpx = pytest.importorskip("httpx")
    try:
        from litellm.llms.custom_httpx.http_handler import HTTPHandler
    except ImportError:
        pytest.skip("litellm without HTTPHandler")

    bodies: list[dict[str, Any]] = []

    def handler(request: Any) -> Any:
        bodies.append(json.loads(request.content))
        if len(bodies) == 1:
            content = [
                dict(THINKING[0]),
                {"type": "tool_use", "id": "toolu_1", "name": "navigate_to",
                 "input": {"x": 1, "y": 2}},
            ]
            stop = "tool_use"
        else:
            content = [{"type": "text", "text": "done"}]
            stop = "end_turn"
        return httpx.Response(200, json={
            "id": f"msg_{len(bodies)}", "type": "message", "role": "assistant",
            "model": "claude-sonnet-5-6", "content": content, "stop_reason": stop,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        })

    client = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(handler)))
    real_completion = litellm.completion

    def completion(**kw: Any) -> Any:
        return real_completion(api_key="sk-ant-test", client=client, **kw)

    monkeypatch.setattr(litellm, "completion", completion)
    calls: list[Any] = []
    agent = ToolCallingAgent(_tools(calls), model="anthropic/claude-sonnet-5-6")
    assert agent.run("go to (1, 2)") == "done"
    assert calls == [(1, 2)]
    assert len(bodies) == 2
    replayed = bodies[1]["messages"][1]
    assert replayed["role"] == "assistant"
    assert [b["type"] for b in replayed["content"]][:2] == ["thinking", "tool_use"]
    assert replayed["content"][0]["signature"] == "sig-1"
