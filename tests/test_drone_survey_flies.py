"""demos/drone_survey/demo.py must fly its drones, not only say so.

The survey used to print "Sectors covered: 10/10" while the planner refused
every task and no drone left the ground.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from apyrobo import Agent, MockAdapter

DEMO = Path(__file__).resolve().parent.parent / "demos" / "drone_survey" / "demo.py"


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.delenv("APYROBO_DEMO_PACE", raising=False)
    spec = importlib.util.spec_from_file_location("drone_survey_flies_demo", DEMO)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)  # dataclasses look it up by name
    spec.loader.exec_module(module)
    return module


def test_every_drone_ends_at_the_centre_of_its_sector(demo, monkeypatch, capsys):
    adapters: dict[str, MockAdapter] = {}

    def recording_adapter(name):
        adapters[name] = MockAdapter(name)
        return adapters[name]

    monkeypatch.setattr(demo, "MockAdapter", recording_adapter)
    demo.main(["--fleet-size", "12"])

    assert len(adapters) == 12
    for i in range(12):
        centre = demo.sector_to_coords(i % demo.GRID_COLUMNS, i // demo.GRID_COLUMNS)
        assert adapters[f"drone_{i:02d}"].get_position() == pytest.approx(centre)
    captured = capsys.readouterr()
    assert "Sectors covered: 12/12  (100% avg coverage)" in captured.out
    assert "not planned" not in captured.out + captured.err


def test_a_drone_that_cannot_move_does_not_cover_its_sector(demo, monkeypatch, capsys):
    class Grounded(MockAdapter):
        def move(self, x, y, speed=None):
            if self.robot_name == "drone_03":
                raise RuntimeError("motors locked")
            super().move(x, y, speed)

    monkeypatch.setattr(demo, "MockAdapter", Grounded)
    with pytest.raises(SystemExit) as exc:
        demo.main([])
    assert exc.value.code == 1
    out = capsys.readouterr().out
    line = next(line for line in out.splitlines() if "[drone_03] sector" in line)
    assert "not surveyed" in line
    assert "Sectors covered: 9/10  (90% avg coverage)" in out


def test_a_task_the_planner_refuses_does_not_cover_a_sector(demo, monkeypatch):
    class RefusingAgent(Agent):
        def plan(self, task, robot, **kwargs):
            return super().plan("go to (1, 1) and (2, 2)", robot, **kwargs)

    result = demo.survey_sector("drone_00", 0, 0, RefusingAgent(provider="rule"))
    assert result.error == "the planner refused the task"
    assert result.coverage_pct == 0.0
    assert result.anomalies == []
