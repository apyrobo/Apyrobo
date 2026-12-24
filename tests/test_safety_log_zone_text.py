"""The safety log names a zone the same way the refusal does, not as a dict."""
from __future__ import annotations

import logging

import pytest

from apyrobo.core.robot import Robot
from apyrobo.safety.enforcer import SafetyEnforcer, SafetyPolicy, SafetyViolation

ZONE = {"x_min": 2.0, "y_min": 2.0, "x_max": 4.0, "y_max": 4.0}


def _enforcer(zones: list[dict] | None = None) -> SafetyEnforcer:
    policy = SafetyPolicy(name="zoned", collision_zones=list(zones or []))
    return SafetyEnforcer(Robot.discover("mock://logtext"), policy=policy)


def _safety_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("SAFETY:")]


def test_rejection_log_names_zone_in_words(caplog: pytest.LogCaptureFixture) -> None:
    enforcer = _enforcer([ZONE])
    with caplog.at_level(logging.INFO, logger="apyrobo"), pytest.raises(SafetyViolation) as exc:
        enforcer.move(3.0, 3.0)
    lines = [m for m in _safety_lines(caplog) if "REJECTED" in m]
    assert len(lines) == 1
    assert "collision zone (x 2 to 4, y 2 to 4) (policy: zoned)" in lines[0]
    assert "x_min" not in lines[0]
    assert "(x 2 to 4, y 2 to 4)" in str(exc.value)


def test_rejection_log_names_a_named_zone(caplog: pytest.LogCaptureFixture) -> None:
    enforcer = _enforcer([dict(ZONE, name="dock")])
    with caplog.at_level(logging.INFO, logger="apyrobo"), pytest.raises(SafetyViolation):
        enforcer.move(3.0, 3.0)
    lines = [m for m in _safety_lines(caplog) if "REJECTED" in m]
    assert "collision zone 'dock' (x 2 to 4, y 2 to 4)" in lines[0]


def test_added_zone_log_names_zone_in_words(caplog: pytest.LogCaptureFixture) -> None:
    enforcer = _enforcer()
    with caplog.at_level(logging.INFO, logger="apyrobo"):
        enforcer.add_collision_zone(dict(ZONE))
    lines = [m for m in _safety_lines(caplog) if "Added collision zone" in m]
    assert lines == ["SAFETY: Added collision zone: (x 2 to 4, y 2 to 4)"]


def test_move_outside_zone_logs_no_rejection(caplog: pytest.LogCaptureFixture) -> None:
    enforcer = _enforcer([ZONE])
    with caplog.at_level(logging.INFO, logger="apyrobo"):
        enforcer.move(1.0, 1.0)
    assert not [m for m in _safety_lines(caplog) if "REJECTED" in m]
