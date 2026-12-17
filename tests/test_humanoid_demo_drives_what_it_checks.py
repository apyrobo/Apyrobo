"""demos/humanoid_nlp/demo.py must drive what it checked, and count honestly.

It used to check "navigate at 0.2 m/s to kitchen" and then drive every allowed
task to (2, 1) at 0.5 m/s, above its own 0.3 m/s rule, and to print
"Policy accuracy: 6/6 correct" whatever the check had said.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
from pathlib import Path

import pytest

from apyrobo import MockAdapter

DEMO = Path(__file__).resolve().parent.parent / "demos" / "humanoid_nlp" / "demo.py"


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.delenv("APYROBO_DEMO_PACE", raising=False)
    spec = importlib.util.spec_from_file_location("humanoid_drives_demo", DEMO)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)  # dataclasses look it up by name
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def moves(demo, monkeypatch):
    seen: list[tuple[float, float, float | None]] = []

    class Recording(MockAdapter):
        def move(self, x, y, speed=None):
            seen.append((x, y, speed))
            super().move(x, y, speed)

    monkeypatch.setattr(demo, "MockAdapter", Recording)
    return seen


def test_allowed_tasks_drive_to_their_place_at_the_checked_speed(demo, moves, capsys):
    demo.main()
    allowed = [task for task in demo.TASKS if task.expected == "ok"]
    assert moves == [(task.x, task.y, task.speed) for task in allowed]
    assert len({move[:2] for move in moves}) == 3
    assert all(speed <= 0.3 for _, _, speed in moves)  # the demo's own rule
    for task in demo.TASKS:
        assert f"{task.speed} m/s" in task.action and task.place in task.action
    out = capsys.readouterr().out
    assert "Tasks allowed: 3  |  Tasks blocked: 3  |  Policy accuracy: 6/6 correct" in out


def test_a_wrong_verdict_lowers_the_printed_accuracy(demo, moves, monkeypatch, capsys):
    wrong = dataclasses.replace(demo.TASKS[0], speed=1.0)  # expected "ok", gets blocked
    monkeypatch.setattr(demo, "TASKS", [wrong, *demo.TASKS[1:]])
    with pytest.raises(SystemExit) as exc:
        demo.main()
    assert exc.value.code == 1
    assert "Policy accuracy: 5/6 correct" in capsys.readouterr().out
    assert len(moves) == 2


def test_a_failed_drive_is_not_counted_as_allowed(demo, monkeypatch, capsys):
    class Stuck(MockAdapter):
        def move(self, x, y, speed=None):
            if x == 6.0:
                raise RuntimeError("motors locked")
            super().move(x, y, speed)

    monkeypatch.setattr(demo, "MockAdapter", Stuck)
    with pytest.raises(SystemExit) as exc:
        demo.main()
    assert exc.value.code == 1
    out = capsys.readouterr().out
    line = next(line for line in out.splitlines() if "Guide visitor" in line)
    assert "FAILED" in line
    assert "Tasks allowed: 2  |  Tasks blocked: 3" in out
    assert "Tasks allowed but not completed: 1" in out
