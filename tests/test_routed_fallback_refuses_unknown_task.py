"""A routed agent whose tiers all fail holds the fallback plan to the rule planner's checks.

When every tier of an InferenceRouter fails (wrong API key, no Ollama
running, token budget used up), the router plans with its own rule-based
fallback. Agent.plan did not know the plan came from the rule planner, so a
task it did not recognise ran the last-resort report_status step and came
back "completed": "patrol the warehouse" finished 1/1 steps with the robot
never moving.
"""

from __future__ import annotations

from apyrobo.core.robot import Robot
from apyrobo.inference import router as router_module
from apyrobo.inference.router import InferenceRouter, TokenBudget
from apyrobo.skills.agent import Agent, AgentProvider, RuleBasedProvider


class _Failing(AgentProvider):
    def __init__(self, error: str) -> None:
        self.error = error

    def plan(self, task, available_skills, capabilities, **kwargs):
        raise RuntimeError(self.error)


class _Fixed(AgentProvider):
    def plan(self, task, available_skills, capabilities, **kwargs):
        return [{"skill_id": "navigate_to", "parameters": {"x": 1.0, "y": 1.0}}]


def _router(*tiers: tuple[str, AgentProvider]) -> InferenceRouter:
    router = InferenceRouter(enable_cache=False)
    for name, provider in tiers:
        router.add_tier(name, provider)
    return router


def _failing_router() -> InferenceRouter:
    return _router(
        ("cloud", _Failing("AuthenticationError: invalid x-api-key")),
        ("edge", _Failing("APIConnectionError: Connection refused")),
    )


def test_unknown_task_is_refused_not_completed():
    robot = Robot.discover("mock://turtlebot4")
    agent = Agent(provider="routed", router=_failing_router())

    result = agent.execute("patrol the warehouse", robot)

    assert result.status.value == "failed"
    assert result.steps_completed == 0
    assert "did not recognise" in (result.error or "")


def test_refusal_names_each_tier_error():
    agent = Agent(provider="routed", router=_failing_router())

    graph = agent.plan("patrol the warehouse", Robot.discover("mock://x"))

    assert len(graph) == 0
    assert "cloud: AuthenticationError: invalid x-api-key" in agent.last_refusal
    assert "edge: APIConnectionError: Connection refused" in agent.last_refusal
    assert "The LLM planner failed" in agent.last_refusal
    assert isinstance(agent.planned_by, RuleBasedProvider)


def test_known_task_still_runs_on_the_fallback():
    robot = Robot.discover("mock://turtlebot4")
    agent = Agent(provider="routed", router=_failing_router())

    result = agent.execute("go to (2, 3)", robot)

    assert result.status.value == "completed"
    assert agent.last_refusal is None


def test_a_tier_that_answers_is_not_checked_as_the_rule_planner():
    router = _router(("cloud", _Fixed()))
    agent = Agent(provider="routed", router=router)

    graph = agent.plan("patrol the warehouse", Robot.discover("mock://x"))

    assert len(graph) == 1
    assert router.fallback_reason is None
    assert agent.planned_by is router
    assert agent.fallback_reason is None


def test_token_budget_fallback_says_so():
    router = _router(("cloud", _Fixed()))
    router._token_budget = TokenBudget(monthly_limit=1)
    router._token_budget.record("cloud", input_tokens=10)
    agent = Agent(provider="routed", router=router)

    graph = agent.plan("patrol the warehouse", Robot.discover("mock://x"))

    assert len(graph) == 0
    assert "token budget" in agent.last_refusal


def test_fallback_reason_clears_when_a_tier_answers_again():
    flaky = _Failing("timeout")
    router = _router(("cloud", flaky))
    router.plan("go to (1, 1)", [], [])
    assert router.fallback_reason == "cloud: timeout"

    router._tiers[0].provider = _Fixed()
    router._tiers[0].health.reset()
    router.plan("go to (1, 1)", [], [])
    assert router.fallback_reason is None


def test_module_usage_builds_the_router_the_way_it_can_be_built():
    doc = router_module.__doc__ or ""
    assert "InferenceRouter(config=" not in doc
    assert "InferenceRouter.from_config(" in doc
