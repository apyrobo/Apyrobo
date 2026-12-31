"""A cyclic skill graph fails simulation validation with the cycle named.

SimToRealTransfer.validate used to sort the graph itself before handing it
to the executor, which sorts it again. This pins the result for a cyclic
plan so dropping the first, unused sort cannot change what a caller sees.
"""

from __future__ import annotations

import pytest

from apyrobo.core.robot import Robot
from apyrobo.skills.agent import Agent
from apyrobo.skills.simtoreal import SimToRealTransfer


def _cyclic_graph():
    graph = Agent(provider="rule").plan(
        "go to (1, 1)", Robot.discover("mock://planner_cycle")
    )
    ids = list(graph._skills)
    assert ids, "the rule planner should return at least one step"
    # Make the first step depend on the last one (itself if it is the only
    # step), closing a cycle.
    graph._edges[ids[0]] = [ids[-1]]
    return graph


@pytest.mark.parametrize("with_agent", [False, True])
def test_cyclic_plan_fails_validation_and_names_the_cycle(with_agent):
    transfer = SimToRealTransfer(
        sim_adapter_uri="mock://sim_cycle", real_adapter_uri="mock://real_cycle"
    )
    agent = Agent(provider="rule") if with_agent else None

    result = transfer.validate(_cyclic_graph(), agent=agent)

    assert result.success is False
    assert result.steps_completed == 0
    assert any("Cycle detected" in f for f in result.failures)
