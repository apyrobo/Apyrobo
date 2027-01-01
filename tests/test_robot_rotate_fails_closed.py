"""
Robot.rotate on an adapter that cannot turn in place.

Adapters that keep the base ``CapabilityAdapter.rotate`` (ros2://,
vda5050://) only log a warning there. Robot.rotate used to pass the call
through, so it returned normally and the rotate skill reported success
while the heading never changed. It now raises NotImplementedError naming
the adapter and sends nothing, the same check apyrobo mcp already uses
(``rotate_available``).
"""
from __future__ import annotations

from typing import Any

import pytest

from apyrobo.core.adapters import CapabilityAdapter
from apyrobo.core.robot import Robot
from apyrobo.core.schemas import RobotCapability
from apyrobo.skills.executor import SkillExecutor, SkillStatus
from apyrobo.skills.handlers import dispatch
from apyrobo.skills.skill import BUILTIN_SKILLS
from tests.test_vda5050_adapter import FakeTransport, SimulatedAgv


def _vda5050_robot() -> tuple[Robot, FakeTransport]:
    agv = SimulatedAgv()
    transport = FakeTransport(agv)
    robot = Robot.discover(
        "vda5050://AGV-1", transport=transport, manufacturer="test",
        order_timeout_sec=2.0,
    )
    robot.connect()
    agv.announce()
    return robot, transport


class _NoTurnAdapter(CapabilityAdapter):
    """Keeps the base rotate, like ros2:// does."""

    def __init__(self) -> None:
        self.moves: list[tuple[float, float]] = []

    def get_capabilities(self) -> RobotCapability:
        return RobotCapability(robot_id="no-turn", name="no-turn", capabilities=[])

    def move(self, x: float, y: float, speed: float | None = None) -> None:
        self.moves.append((x, y))

    def stop(self) -> None:
        pass


def _published_orders(transport: FakeTransport) -> list[Any]:
    return [m for t, m in transport.published if not t.endswith("/connection")]


def test_rotate_on_vda5050_raises_and_sends_nothing() -> None:
    robot, transport = _vda5050_robot()
    before = _published_orders(transport)

    with pytest.raises(NotImplementedError, match="Vda5050Adapter cannot turn in place"):
        robot.rotate(1.57)

    assert _published_orders(transport) == before


def test_rotate_on_adapter_with_base_rotate_raises() -> None:
    robot = Robot("no-turn", adapter=_NoTurnAdapter())

    with pytest.raises(NotImplementedError, match="_NoTurnAdapter"):
        robot.rotate(0.5, speed=0.2)


def test_bad_angle_is_still_a_value_error_first() -> None:
    robot = Robot("no-turn", adapter=_NoTurnAdapter())

    with pytest.raises(ValueError):
        robot.rotate(float("nan"))


def test_can_rotate_in_place() -> None:
    robot, _ = _vda5050_robot()
    assert robot.can_rotate_in_place() is False
    assert Robot("no-turn", adapter=_NoTurnAdapter()).can_rotate_in_place() is False
    assert Robot.discover("mock://turtlebot4").can_rotate_in_place() is True


def test_rotate_on_mock_still_turns() -> None:
    robot = Robot.discover("mock://turtlebot4")
    robot.rotate(1.0, speed=0.3)
    assert robot._adapter.rotate_history == [{"angle_rad": 1.0, "speed": 0.3}]


def test_rotate_skill_handler_does_not_report_a_turn() -> None:
    # The handler used to return True here: the turn was only logged.
    robot, _ = _vda5050_robot()

    with pytest.raises(NotImplementedError):
        dispatch("rotate", robot, {"angle_rad": 1.57})


def test_scan_area_does_not_report_a_scan_it_did_not_do() -> None:
    # scan_area used to return True after turns that were only logged.
    robot = Robot("no-turn", adapter=_NoTurnAdapter())

    with pytest.raises(NotImplementedError, match="cannot turn in place"):
        dispatch("scan_area", robot, {"full_rotations": 1})


def test_rotate_skill_still_fails_in_the_executor_on_vda5050() -> None:
    # Pins what already held: vda5050:// has no rotate capability, so the
    # executor refuses the skill before the handler runs.
    robot, _ = _vda5050_robot()
    executor = SkillExecutor(robot)
    executor.state.set("robot_idle", True)

    status = executor.execute_skill(BUILTIN_SKILLS["rotate"], {"angle_rad": 1.57})

    assert status == SkillStatus.FAILED
    assert executor.state.get("last_rotation") is None
