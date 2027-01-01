"""SkillWatchdog refuses a timeout its timer thread cannot wait.

threading.Timer with infinity or a huge number raises OverflowError inside
the timer thread, so the recovery stop() never ran and arm() said nothing;
NaN and negative values fired at once. Both places that take seconds now
check them the way SafetyPolicy does and raise ValueError with the value.
"""
from __future__ import annotations

import threading
import time

import pytest

from apyrobo.safety.watchdog import SkillWatchdog, WatchdogAction

BAD = [float("inf"), float("nan"), -1.0, 0, 1e12, "10", True, None]


class _Robot:
    def __init__(self) -> None:
        self.stops = 0

    def stop(self) -> None:
        self.stops += 1

    def gripper_open(self) -> None:
        pass


@pytest.mark.parametrize("seconds", BAD, ids=repr)
def test_set_timeout_refuses_a_timeout_a_timer_cannot_wait(seconds):
    watchdog = SkillWatchdog(_Robot())
    with pytest.raises(ValueError, match="navigate_to"):
        watchdog.set_timeout("navigate_to", seconds=seconds)


@pytest.mark.parametrize("seconds", BAD, ids=repr)
def test_constructor_refuses_a_default_timeout_a_timer_cannot_wait(seconds):
    with pytest.raises(ValueError, match="default_timeout"):
        SkillWatchdog(_Robot(), default_timeout=seconds)


def test_a_refused_timeout_leaves_the_old_rule_in_place():
    watchdog = SkillWatchdog.default(_Robot())
    before = watchdog.rule_for("navigate_to")
    with pytest.raises(ValueError):
        watchdog.set_timeout("navigate_to", seconds=float("inf"))
    assert watchdog.rule_for("navigate_to") is before


def test_the_message_names_the_value():
    watchdog = SkillWatchdog(_Robot())
    with pytest.raises(ValueError, match="1000000000000"):
        watchdog.set_timeout("navigate_to", seconds=1e12)


def test_largest_timer_wait_is_still_accepted():
    watchdog = SkillWatchdog(_Robot(), default_timeout=threading.TIMEOUT_MAX)
    watchdog.set_timeout("navigate_to", seconds=threading.TIMEOUT_MAX)
    assert watchdog.rule_for("navigate_to").timeout_seconds == threading.TIMEOUT_MAX


def test_a_short_valid_timeout_still_stops_the_robot():
    robot = _Robot()
    watchdog = SkillWatchdog(robot)
    watchdog.set_timeout("navigate_to", seconds=0.05, action=WatchdogAction.STOP)
    with watchdog.arm("navigate_to"):
        deadline = time.monotonic() + 2.0
        while robot.stops == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
    assert robot.stops == 1
    assert len(watchdog.firings) == 1
