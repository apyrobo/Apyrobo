"""docs/api_reference.md's Agent section must match the Agent class.

It said ``Agent.__init__(provider="rule", ...)``, but the default is
``"auto"``, which plans with the LLM provider whenever litellm is installed:
a newcomer with ``apyrobo[llm]`` and no key who wrote ``Agent()`` got an
authentication error and the rule-planner fallback, not the rule planner the
page promised. The page also left out the ``"auto"`` and ``"routed"``
providers and called itself auto-generated, which it is not.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

from apyrobo import Agent
from apyrobo.skills.agent import _PROVIDERS

DOC = Path(__file__).resolve().parents[1] / "docs" / "api_reference.md"


def _agent_section() -> str:
    text = DOC.read_text(encoding="utf-8")
    start = text.index("### `Agent`")
    end = text.index("\n---", start)
    return text[start:end]


def _row(section: str, method: str) -> str:
    for line in section.splitlines():
        if line.startswith(f"| `{method}()`"):
            return line
    raise AssertionError(f"no {method}() row in the Agent table")


def test_init_default_provider_matches_code() -> None:
    default = inspect.signature(Agent.__init__).parameters["provider"].default
    row = _row(_agent_section(), "__init__")
    assert f'provider="{default}"' in row


def test_plan_row_names_every_parameter() -> None:
    row = _row(_agent_section(), "plan")
    for name in inspect.signature(Agent.plan).parameters:
        if name != "self":
            assert name in row, f"plan() row is missing {name!r}"


def test_execute_row_names_the_first_parameters() -> None:
    row = _row(_agent_section(), "execute")
    params = [p for p in inspect.signature(Agent.execute).parameters if p != "self"]
    for name in params[:5]:
        assert name in row, f"execute() row is missing {name!r}"


def test_every_provider_is_listed() -> None:
    providers = _agent_section().split("**Providers:**", 1)[1]
    listed = set(re.findall(r'`"(\w+)"`', providers))
    assert set(_PROVIDERS) | {"auto", "routed"} <= listed


def test_page_does_not_claim_to_be_generated() -> None:
    head = DOC.read_text(encoding="utf-8").split("\n---", 1)[0]
    assert "auto-generated" not in head.lower()
