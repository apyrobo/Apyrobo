"""apyrobo mcp --provider llm: a refusal after the LLM failed says the LLM failed.

With a failing LLM (a wrong API key, no network) the agent falls back to the
rule planner. A task that planner did not recognise was refused with "For other
tasks, use move_to and rotate directly, or start the server with --provider
llm", though the server was started that way, and the LLM's error was only in
a warning on stderr, which the model never sees.
"""

from __future__ import annotations

import json

from apyrobo.mcp_server import _DROPPED_ACTION, _NOT_UNDERSTOOD, build_server
from apyrobo.skills.agent import Agent, AgentProvider

_KEY_ERROR = "AuthenticationError: Incorrect API key provided: sk-dummy"


class _FailingProvider(AgentProvider):
    def plan(self, task, available_skills, capabilities, **kwargs):
        raise RuntimeError(_KEY_ERROR)


def _failing_agent() -> Agent:
    agent = Agent(provider="rule")
    agent._provider = _FailingProvider()
    return agent


def _server(agent=None, **kwargs):
    server = build_server(max_speed=0.5, agent=agent, **kwargs)
    server.handle({
        "jsonrpc": "2.0", "id": 0, "method": "initialize",
        "params": {"protocolVersion": "2025-11-25", "capabilities": {}},
    })
    return server


def _call(server, name, arguments):
    resp = server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    })
    return resp["result"]


def _plan(server, task):
    result = _call(server, "plan_task", {"task": task})
    return json.loads(result["content"][0]["text"])


def test_both_refusals_end_with_the_phrase_we_replace():
    assert _NOT_UNDERSTOOD.endswith(", or start the server with --provider llm.")
    assert _DROPPED_ACTION.endswith(", or start the server with --provider llm.")


def test_execute_task_names_the_llm_error():
    result = _call(_server(_failing_agent()), "execute_task",
                   {"task": "scan the warehouse perimeter"})
    assert result["isError"] is True
    text = result["content"][0]["text"]
    assert text.startswith("Not planned: the rule planner did not recognise this task")
    assert "use move_to and rotate directly. The LLM planner failed (" + _KEY_ERROR + ")" in text
    assert text.endswith("fix that error to plan other tasks.")
    assert "--provider llm" not in text


def test_plan_task_names_the_llm_error():
    plan = _plan(_server(_failing_agent()), "scan the warehouse perimeter")
    assert plan["can_proceed"] is False
    assert "The LLM planner failed (" + _KEY_ERROR + ")" in plan["reason"]
    assert "--provider llm" not in plan["reason"]


def test_dropped_action_refusal_names_the_llm_error():
    text = _call(_server(_failing_agent()), "execute_task",
                 {"task": "go to (1, 1) and take a photo"})["content"][0]["text"]
    assert "and do the rest yourself. The LLM planner failed (" + _KEY_ERROR + ")" in text
    assert "--provider llm" not in text


def test_rule_server_keeps_its_hint():
    text = _call(_server(), "execute_task", {"task": "scan the warehouse perimeter"})[
        "content"][0]["text"]
    assert text.startswith(_NOT_UNDERSTOOD)
    assert "LLM planner failed" not in text


def test_a_task_the_rule_planner_plans_still_runs():
    result = _call(_server(_failing_agent()), "execute_task", {"task": "go to (1, 1)"})
    assert result.get("isError") is not True
    assert json.loads(result["content"][0]["text"])["status"] == "completed"
