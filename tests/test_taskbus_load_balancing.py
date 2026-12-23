"""TaskBus routing: what dispatch() does with load and capabilities, as documented."""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from apyrobo import Agent, MockAdapter, Robot
from apyrobo.coordination.bus import MultiAgentCoordinator, TaskBus

REPO = Path(__file__).resolve().parent.parent
DOC = REPO / "docs" / "concepts" / "multi_agent_coordination.md"


class SlowAgent(Agent):
    """A rule agent whose plan() holds until released, so a task stays in flight."""

    def __init__(self, release: threading.Event) -> None:
        super().__init__(provider="rule")
        self._release = release

    def plan(self, task, robot):  # type: ignore[override]
        self._release.wait(timeout=5.0)
        return super().plan(task, robot)


def _fleet(bus, agents):
    coords = []
    for i, agent in enumerate(agents):
        name = f"picker_{i}"
        coord = MultiAgentCoordinator(
            agent, Robot(f"mock://{name}", MockAdapter(name)), bus,
            agent_id=name, capabilities=["PICK", "NAVIGATE"],
        )
        coord.start()
        coords.append(coord)
    return coords


@pytest.fixture
def stop_all():
    coords: list[MultiAgentCoordinator] = []
    yield coords
    for coord in coords:
        coord.stop()


def test_a_task_being_planned_counts_as_load(stop_all):
    release = threading.Event()
    bus = TaskBus(timeout=10.0)
    stop_all.extend(_fleet(bus, [SlowAgent(release), SlowAgent(release)]))
    first, second = stop_all

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(bus.dispatch, "go to (1, 1)", required_capability="PICK")
        deadline = time.monotonic() + 5.0
        # Wait until the first agent's worker has taken the task off its queue.
        while first._task_queue.qsize() or first.queue_depth == 0:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert first.queue_depth == 1
        assert bus._select_agent("PICK") is second
        release.set()
        assert fut.result().agent_id == "picker_0"
    deadline = time.monotonic() + 5.0
    while first.queue_depth:  # the count drops just after the result is sent
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_concurrent_dispatches_spread(stop_all):
    release = threading.Event()
    bus = TaskBus(timeout=10.0)
    stop_all.extend(_fleet(bus, [SlowAgent(release) for _ in range(3)]))

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = []
        for i in range(3):
            futs.append(pool.submit(
                bus.dispatch, f"go to ({i}, 1)", required_capability="PICK"))
            deadline = time.monotonic() + 5.0
            while sum(c.queue_depth for c in stop_all) < i + 1:
                assert time.monotonic() < deadline
                time.sleep(0.01)
        release.set()
        agents = sorted(f.result().agent_id for f in futs)
    assert agents == ["picker_0", "picker_1", "picker_2"]


def test_sequential_dispatches_go_to_the_first_agent(stop_all):
    bus = TaskBus(timeout=10.0)
    stop_all.extend(_fleet(bus, [Agent(provider="rule") for _ in range(3)]))
    ids = [bus.dispatch("go to (1, 1)", required_capability="PICK").agent_id
           for _ in range(3)]
    assert ids == ["picker_0"] * 3


def test_unknown_capability_falls_back_to_any_agent(stop_all):
    bus = TaskBus(timeout=10.0)
    stop_all.extend(_fleet(bus, [Agent(provider="rule")]))
    result = bus.dispatch("go to (1, 1)", required_capability="WELD")
    assert result.success is True
    assert result.agent_id == "picker_0"


def test_docs_do_not_promise_round_robin():
    text = DOC.read_text()
    assert "round-robin" not in text
    assert "one after another" in text
    assert "least-loaded agent of any capability" in text
