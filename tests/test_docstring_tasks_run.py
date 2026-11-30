"""The first examples a new user reads must run with the default rule planner.

help(apyrobo), the Agent class docstring and the CLI module usage block each
show a task string. The rule planner refuses free text with no coordinates,
so every example task shown there must plan and execute on mock://, and the
package docstring must use the same pitch as pyproject and apyrobo --help.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

import apyrobo
import apyrobo.cli
from apyrobo import Agent, Robot
from apyrobo.core.schemas import TaskStatus
from apyrobo.skills import agent as agent_module

ROOT = Path(__file__).resolve().parent.parent

_EXECUTE_TASK = re.compile(r'agent\.execute\(task="([^"]+)"')
_CLI_TASK = re.compile(r'python -m apyrobo\.cli (plan|execute) "([^"]+)"')


def _execute_tasks(doc: str) -> list[str]:
    tasks = _EXECUTE_TASK.findall(doc)
    assert tasks, "docstring shows no agent.execute(task=...) example"
    return tasks


@pytest.mark.parametrize(
    "doc",
    [apyrobo.__doc__, agent_module.Agent.__doc__],
    ids=["apyrobo.__doc__", "Agent.__doc__"],
)
def test_docstring_execute_examples_complete_with_rule_planner(doc: str) -> None:
    # The last execute() example is the one shown with Agent(provider="rule");
    # the Agent docstring's earlier urgency example belongs to the routed agent.
    for task in _execute_tasks(doc)[-1:]:
        robot = Robot.discover("mock://turtlebot4")
        result = Agent(provider="rule").execute(task=task, robot=robot)
        assert result.status == TaskStatus.COMPLETED, (task, result)


def test_cli_usage_examples_exit_zero() -> None:
    examples = _CLI_TASK.findall(apyrobo.cli.__doc__)
    assert examples, "CLI usage block shows no plan/execute example"
    for command, task in examples:
        proc = subprocess.run(
            [sys.executable, "-m", "apyrobo.cli", command, task,
             "--robot", "mock://tb4"],
            capture_output=True, text=True, timeout=120, cwd=ROOT,
        )
        assert proc.returncode == 0, (command, task, proc.stdout, proc.stderr)


def test_package_docstring_uses_safety_layer_pitch() -> None:
    doc = apyrobo.__doc__
    assert "orchestration layer" not in doc.lower()
    first_line = doc.strip().splitlines()[0]
    assert "safety layer between AI agents and robots" in first_line


def test_free_text_example_is_explained_not_run() -> None:
    for doc in (apyrobo.__doc__, agent_module.Agent.__doc__):
        if "room 3" in doc:
            assert 'provider="llm"' in doc


def test_readme_diagram_and_comparison_use_safety_layer() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "APYROBO Orchestration Layer" not in readme
    assert "APYROBO Safety Layer" in readme
    comparison = (ROOT / "docs" / "comparison.md").read_text(encoding="utf-8")
    focus = next(line for line in comparison.splitlines()
                 if line.startswith("| **Focus** |"))
    assert "orchestration layer" not in focus.lower()
    assert "Safety layer" in focus
