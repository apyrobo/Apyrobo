"""A TaskBus broadcast plans a stop; it never stops a robot. The docs say so.

The multi-agent guide, llms.txt and the warehouse demo used to offer
``bus.broadcast("emergency_stop")`` as the way to halt a fleet. Every agent
answered ``success=True`` while no robot's ``stop()`` was called.
"""

from __future__ import annotations

import re
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from apyrobo import Agent, MockAdapter, Robot, SafetyEnforcer, SafetyPolicy
from apyrobo.coordination.bus import MultiAgentCoordinator, TaskBus

REPO = Path(__file__).resolve().parent.parent
GUIDE = REPO / "docs" / "concepts" / "multi_agent_coordination.md"
WAREHOUSE = REPO / "demos" / "warehouse_robots"


class RecordingAdapter(MockAdapter):
    """Records when stop() reached the robot, then takes *delay* to answer."""

    def __init__(self, name: str, delay: float = 0.0, error: Exception | None = None):
        super().__init__(name)
        self.stopped_at: float | None = None
        self._delay = delay
        self._error = error

    def stop(self) -> None:
        self.stopped_at = time.monotonic()
        if self._delay:
            threading.Event().wait(self._delay)
        if self._error:
            raise self._error
        super().stop()


def _guide_stop_fleet():
    text = GUIDE.read_text(encoding="utf-8")
    [block] = [b for b in re.findall(r"```python\n(.*?)```", text, re.S) if "def stop_fleet" in b]
    scope: dict = {}
    exec(compile(block, str(GUIDE), "exec"), scope)
    return scope["stop_fleet"]


@pytest.mark.parametrize("task", ["stop", "emergency_stop"])
def test_broadcast_stop_reports_success_but_stops_nothing(task):
    """If this starts failing, broadcast stops robots now: update the docs."""
    bus = TaskBus(timeout=5.0)
    adapters = [RecordingAdapter(n) for n in ("a", "b")]
    coords = [
        MultiAgentCoordinator(
            Agent(provider="rule"), Robot(f"mock://{a.robot_name}", a), bus,
            agent_id=a.robot_name, capabilities=["NAVIGATE"],
        )
        for a in adapters
    ]
    for c in coords:
        c.start()
    try:
        results = bus.broadcast(task)
    finally:
        for c in coords:
            c.stop()
    assert [r.success for r in results] == [True, True]
    assert [a.stopped_at for a in adapters] == [None, None]


def test_guide_stop_fleet_is_not_held_up_by_a_slow_robot():
    adapters = [RecordingAdapter("slow", delay=1.0)] + [
        RecordingAdapter(f"r{i}") for i in range(4)
    ]
    start = time.monotonic()
    failed = _guide_stop_fleet()([Robot(f"mock://{a.robot_name}", a) for a in adapters])
    assert failed == []
    assert all(a.stopped_at is not None for a in adapters)
    assert max(a.stopped_at for a in adapters) - start < 0.9


def test_guide_stop_fleet_reports_a_failed_stop_and_stops_the_rest():
    bad = RecordingAdapter("bad", error=ConnectionError("link down"))
    good = RecordingAdapter("good")
    robots = [Robot(f"mock://{a.robot_name}", a) for a in (bad, good)]
    [(robot, exc)] = _guide_stop_fleet()(robots)
    assert robot is robots[0]
    assert isinstance(exc, ConnectionError)
    assert good.stopped_at is not None
    assert _guide_stop_fleet()([]) == []


def test_nothing_offers_broadcast_as_a_stop():
    guide = GUIDE.read_text(encoding="utf-8")
    assert "Do not use `broadcast()` to stop robots" in guide
    assert "`bus.broadcast(\"stop\")` stops nothing" in (REPO / "llms.txt").read_text(
        encoding="utf-8"
    )
    pages = [REPO / "README.md", REPO / "llms.txt", *(REPO / "docs").rglob("*.md")]
    pages += [p for p in (REPO / "demos").rglob("*") if p.suffix in (".py", ".md")]
    offenders = [
        str(p.relative_to(REPO))
        for p in pages
        if re.search(r"broadcast\(['\"]emergency_stop", p.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_warehouse_speed_hint_caps_a_move():
    demo = (WAREHOUSE / "demo.py").read_text(encoding="utf-8")
    [hint] = re.findall(r"`(SafetyEnforcer\([^`]+\))`", demo)
    speeds = []

    class SpeedAdapter(MockAdapter):
        def move(self, x, y, speed=None):
            speeds.append(speed)
            return super().move(x, y, speed)

    scope = {
        "robot": Robot("mock://r", SpeedAdapter("r")),
        "SafetyEnforcer": SafetyEnforcer,
        "SafetyPolicy": SafetyPolicy,
    }
    eval(hint, scope).move(1.0, 1.0, speed=1.2)
    assert speeds == [0.5]


def test_llms_txt_policy_check_line_parses():
    line = re.search(r"^(apyrobo policy check .*?)\s+#", (REPO / "llms.txt").read_text(), re.M)
    assert line is not None
    proc = subprocess.run(
        [sys.executable, "-m", "apyrobo.cli", *shlex.split(line.group(1))[1:], "--db", ":memory:"],
        capture_output=True, text=True, timeout=60, cwd=REPO,
    )
    assert "unrecognized arguments" not in proc.stderr
    assert proc.returncode == 0, proc.stderr
