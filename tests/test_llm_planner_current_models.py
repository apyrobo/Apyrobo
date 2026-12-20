"""LLM planning reaches current models, and an empty answer ends in a clear error.

The planners sent ``temperature=0.1``. litellm refuses that for newer Claude and
GPT models before it sends anything, so every plan fell back to the rule planner.
No real model is called here: a server on localhost answers in its place.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import ModuleType, SimpleNamespace

import pytest

from apyrobo.core.robot import Robot
from apyrobo.skills.agent import Agent, LLMProvider, RuleBasedProvider, ToolCallingProvider

SKILLS = [{"skill_id": "navigate_to", "description": "Drive", "parameters": {"x": 0.0, "y": 0.0}}]
PLAN = [{"skill_id": "navigate_to", "parameters": {"x": 1.0, "y": 2.0}}]
OUT_OF_TOKENS = "model m returned an empty answer: it used all 4096 tokens"


# --- what the planners send, and what they do with an empty answer ---------


def _answer(content, finish_reason="stop"):
    message = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)])


def _chunk(content, finish_reason=None):
    delta = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)])


@pytest.fixture
def fake_litellm(monkeypatch):
    """Stands in for litellm: records each call and returns the queued answers."""
    module = ModuleType("litellm")

    class BadRequestError(Exception):
        pass

    def completion(**kwargs):
        module.calls.append(kwargs)
        answer = module.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    module.calls, module.answers = [], []
    module.exceptions = SimpleNamespace(BadRequestError=BadRequestError)
    module.completion = completion
    monkeypatch.setitem(sys.modules, "litellm", module)
    return module


def test_no_planner_call_sets_a_temperature(fake_litellm):
    text = json.dumps(PLAN)
    fake_litellm.answers = [
        _answer(text),
        [_chunk(text), _chunk(None, "stop")],
        fake_litellm.exceptions.BadRequestError("no tool_choice"),
        _answer(text),
    ]
    assert LLMProvider("m").plan("t", SKILLS, []) == PLAN
    list(LLMProvider("m").stream_plan("t", SKILLS, []))
    assert ToolCallingProvider("m").plan("t", SKILLS, []) == PLAN  # tools, then text

    assert len(fake_litellm.calls) == 4
    assert not any("temperature" in call for call in fake_litellm.calls)
    # Room for a reasoning model to think before it writes the plan.
    assert [call["max_tokens"] for call in fake_litellm.calls[:2]] == [4096, 4096]


@pytest.mark.parametrize("content", [None, "", "  \n"])
def test_an_empty_answer_is_a_clear_error(fake_litellm, content):
    fake_litellm.answers = [_answer(content, "length"), _answer(content, "refusal")]
    with pytest.raises(RuntimeError, match=OUT_OF_TOKENS):
        LLMProvider("m").plan("t", SKILLS, [])
    with pytest.raises(RuntimeError, match=r"empty answer \(finish_reason: refusal\)"):
        LLMProvider("m").plan("t", SKILLS, [])


def test_an_empty_stream_is_a_clear_error(fake_litellm):
    fake_litellm.answers = [[_chunk(None), _chunk(None, "length")]]
    with pytest.raises(RuntimeError, match=OUT_OF_TOKENS):
        list(LLMProvider("m").stream_plan("t", SKILLS, []))


def test_an_empty_plan_is_not_an_empty_answer(fake_litellm):
    """The prompt tells the model to answer [] when the task is impossible."""
    fake_litellm.answers = [_answer("[]"), [_chunk("[]"), _chunk(None, "stop")]]
    assert LLMProvider("m").plan("t", SKILLS, []) == []
    assert list(LLMProvider("m").stream_plan("t", SKILLS, [])) == []


def test_the_agent_says_why_the_llm_did_not_plan(fake_litellm, caplog):
    fake_litellm.answers = [_answer(None, "length")]
    agent = Agent(provider="llm", model="m")
    with caplog.at_level(logging.WARNING, logger="apyrobo.skills.agent"):
        agent.plan("go to (1, 2)", Robot.discover("mock://turtlebot4"))
    assert isinstance(agent.planned_by, RuleBasedProvider)
    assert "model m returned an empty answer" in caplog.text


# --- through the real litellm, to a server on localhost --------------------


@pytest.fixture
def model_server(monkeypatch):
    """Answers like Anthropic's and OpenAI's APIs, and keeps the request bodies."""
    bodies: list[dict] = []
    text = json.dumps(PLAN)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            bodies.append(body)
            if self.path.endswith("/messages"):
                reply = {
                    "id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
                    "content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
                    "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1},
                }
            else:
                reply = {
                    "id": "c1", "object": "chat.completion", "created": 1, "model": body["model"],
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": text}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")  # no download on import
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    monkeypatch.setenv("ANTHROPIC_API_BASE", base)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("OPENAI_API_BASE", f"{base}/v1")
    monkeypatch.setenv("OPENAI_BASE_URL", f"{base}/v1")
    yield bodies
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("provider", ["llm", "tool_calling"])
@pytest.mark.parametrize(
    "model", ["claude-sonnet-5-5", "claude-opus-4-7", "gpt-5", "gpt-6-luna", "gpt-4o"]
)
def test_the_request_leaves_litellm_and_the_llm_makes_the_plan(model_server, provider, model):
    pytest.importorskip("litellm")
    agent = Agent(provider=provider, model=model)
    graph = agent.plan("go to (1, 2)", Robot.discover("mock://turtlebot4"))

    assert agent.planned_by is agent._provider, "the rule planner answered instead"
    assert len(graph) == 1
    [body] = model_server
    assert "temperature" not in body
