"""A battery level that was not measured must not read as a full battery.

sensor_msgs/BatteryState carries NaN when the driver cannot measure the
level. Clamping NaN to 0..100 gave 100, so a robot refused at 5% was allowed
to drive after one such message.
"""

from __future__ import annotations

import logging
import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import apyrobo.operations as operations
from apyrobo.core.robot import Robot
from apyrobo.operations import BatteryMonitor
from apyrobo.safety.enforcer import SafetyEnforcer, SafetyPolicy, SafetyViolation

NOT_READINGS = [math.nan, math.inf, -math.inf]


@pytest.mark.parametrize("value", NOT_READINGS)
def test_the_last_level_is_kept(value):
    battery = BatteryMonitor("r1")
    battery.update(percentage=5.0)
    battery.update(percentage=value)
    assert battery.percentage == 5.0
    assert battery.status == "critical"


@pytest.mark.parametrize("value", NOT_READINGS)
def test_a_low_robot_is_still_refused(value):
    robot = Robot.discover("mock://battery")
    battery = BatteryMonitor("r1")
    enforcer = SafetyEnforcer(
        robot, policy=SafetyPolicy(min_battery_pct=15.0), battery_monitor=battery
    )
    battery.update(percentage=5.0)
    battery.update(percentage=value)
    with pytest.raises(SafetyViolation, match="below minimum"):
        enforcer.move(1.0, 0.0)
    assert robot.get_position() == (0.0, 0.0)


def test_the_rest_of_the_message_still_counts():
    battery = BatteryMonitor("r1")
    battery.update(percentage=50.0)
    battery.update(percentage=math.nan, voltage=11.5, is_charging=True)
    assert (battery.percentage, battery.voltage, battery.is_charging) == (50.0, 11.5, True)


def test_one_warning_until_a_real_reading_comes_back(caplog):
    battery = BatteryMonitor("r1")
    with caplog.at_level(logging.WARNING, logger="apyrobo.operations"):
        battery.update(percentage=math.nan)
        battery.update(percentage=math.nan)
        assert len(caplog.records) == 1
        assert "battery checks keep using 100.0%" in caplog.text
        battery.update(percentage=60.0)
        battery.update(percentage=math.nan)
    assert len(caplog.records) == 2
    assert battery.percentage == 60.0


def test_ros2_message_with_an_unmeasured_level(monkeypatch):
    monkeypatch.setattr(operations, "_HAS_ROS2", True)
    for name in ("BatteryState", "QoSProfile", "ReliabilityPolicy", "DurabilityPolicy"):
        monkeypatch.setattr(operations, name, MagicMock(), raising=False)
    node = MagicMock()
    battery = BatteryMonitor("r1")
    dock = MagicMock()
    battery.set_return_to_dock_callback(dock)
    assert battery.attach_ros2(node)
    on_message = node.create_subscription.call_args[0][2]

    on_message(SimpleNamespace(percentage=0.05, voltage=11.0, power_supply_status=2))
    assert battery.percentage == pytest.approx(5.0)
    on_message(SimpleNamespace(percentage=math.nan, voltage=10.9, power_supply_status=2))
    assert battery.percentage == pytest.approx(5.0)
    assert battery.voltage == 10.9
    assert dock.call_count == 2  # still critical, so still sent to the dock
