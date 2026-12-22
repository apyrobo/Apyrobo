"""docs/pilot_reference_stack.md only claims what the pilot stack does.

The page used to say the `strict` safety preset was active by default with an
explicit opt-out, that the base image was ``ros:humble-desktop`` with a
TurtleBot4 simulator installed, and that the strict policy sat at
``enforcer.py:205``. The pilot demo drives a bare robot (no SafetyEnforcer),
the default preset is ``default`` (1.5 m/s), and the image is
``ros:humble-ros-base`` with TurtleBot3 only.
"""

from __future__ import annotations

import re
from pathlib import Path

from apyrobo.config import ApyroboConfig
from apyrobo.core.robot import Robot
from apyrobo.safety.enforcer import STRICT_POLICY, SafetyEnforcer

ROOT = Path(__file__).resolve().parent.parent
DOC = (ROOT / "docs" / "pilot_reference_stack.md").read_text()
DEMO = (ROOT / "demos" / "nav2_gazebo" / "demo.py").read_text()
DOCKERFILE = (ROOT / "docker" / "Dockerfile.gazebo").read_text()


def test_no_claim_that_strict_is_on_by_default():
    assert "active by default" not in DOC
    assert "opt-out" not in DOC


def test_demo_really_runs_without_an_enforcer():
    # The doc says the demo has no safety layer; if one is added, update it.
    assert "SafetyEnforcer" not in DEMO
    assert 'Agent(provider="rule")' in DEMO


def test_unnamed_policy_is_default_not_strict():
    assert "`default` preset (1.5 m/s)" in DOC
    assert ApyroboConfig().safety_policy().name == "default"
    assert ApyroboConfig().safety_policy().max_speed == 1.5
    enforcer = SafetyEnforcer(Robot.discover("mock://pilot"))
    assert enforcer.policy.name == "default"


def test_strict_preset_named_in_the_doc_exists():
    assert "0.5 m/s" in DOC
    enforcer = SafetyEnforcer(Robot.discover("mock://pilot"), policy="strict")
    assert enforcer.policy is STRICT_POLICY
    assert STRICT_POLICY.max_speed == 0.5


def test_base_image_line_matches_the_dockerfile():
    match = re.search(r"`FROM (\S+)` in `docker/Dockerfile.gazebo`", DOC)
    assert match, "ROS version row should quote the Dockerfile's FROM line"
    assert f"FROM {match.group(1)}" in DOCKERFILE
    assert "turtlebot4-simulator" not in DOCKERFILE
    assert "turtlebot4-simulator" not in DOC


def test_every_referenced_path_exists():
    paths = re.findall(r"`((?:docker|demos|tests|apyrobo)/[^`\s]+)`", DOC)
    assert paths
    for rel in paths:
        assert (ROOT / rel).exists(), rel
    assert re.search(r"\.py:\d+", DOC) is None, "line numbers go stale"
