"""charging_cycle.py reads the robot's battery when the adapter reports one."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

from apyrobo import Robot

WORKFLOWS = Path(__file__).resolve().parent.parent / "examples" / "workflows"


def _load() -> ModuleType:
    path = WORKFLOWS / "charging_cycle.py"
    spec = importlib.util.spec_from_file_location("wf_charging_battery", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Health:
    def __init__(self, health: dict) -> None:
        self._health = health

    def get_health(self) -> dict:
        return self._health


def test_mock_robot_uses_the_simulated_level():
    charging = _load()
    robot = Robot.discover("mock://charger")
    assert charging.read_battery(robot, "mock://charger", 0) == (charging.simulate_battery(0), True)


def test_a_reported_level_is_used_on_a_real_robot():
    charging = _load()
    assert charging.read_battery(_Health({"battery_pct": 55.0}), "ros2://bot", 0) == (55.0, False)


def test_no_reported_level_falls_back_to_simulated():
    charging = _load()
    assert charging.read_battery(_Health({"state": "connected"}), "ros2://bot", 1) == (
        charging.simulate_battery(1),
        True,
    )


def test_a_full_real_battery_does_not_send_the_robot_to_the_dock(monkeypatch, capsys):
    charging = _load()
    robot = Robot.discover("mock://charger")
    monkeypatch.setattr(robot, "get_health", lambda: {"battery_pct": 80.0})
    monkeypatch.setattr(charging.Robot, "discover", staticmethod(lambda uri: robot))
    tasks: list[str] = []
    real = charging.Agent

    class Agent(real):  # type: ignore[misc, valid-type]
        def execute(self, task, robot, **kwargs):  # type: ignore[override]
            tasks.append(task)
            return super().execute(task=task, robot=robot, **kwargs)

    monkeypatch.setattr(charging, "Agent", Agent)
    assert charging.charging_cycle("ros2://bot", threshold=20.0, max_steps=3) is True
    out = capsys.readouterr().out
    assert tasks == []
    assert "battery=80%  docked=False" in out
    assert "simulated" not in out


def test_a_robot_with_no_battery_reading_says_the_level_is_simulated(monkeypatch, capsys):
    charging = _load()
    robot = Robot.discover("mock://charger")
    monkeypatch.setattr(robot, "get_health", lambda: {"state": "connected"})
    monkeypatch.setattr(charging.Robot, "discover", staticmethod(lambda uri: robot))
    charging.charging_cycle("ros2://bot", threshold=20.0, max_steps=10)
    out = capsys.readouterr().out
    assert "reports no battery level, so the level below is simulated" in out
    assert "battery=18% (simulated)" in out
