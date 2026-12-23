"""docs/gz_sim_port.md must point at code that exists, by name, not by line."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = (ROOT / "docs" / "gz_sim_port.md").read_text()
BRIDGE = (ROOT / "apyrobo" / "core" / "ros2_bridge.py").read_text()


def test_no_line_number_references():
    assert not re.search(r"\bline \d+\)", DOC)


def test_distro_check_named_and_accepts_jazzy():
    assert "`_ros_compat_layer()`" in DOC
    body = BRIDGE.split("def _ros_compat_layer()", 1)[1].split("\ndef ", 1)[0]
    assert '"jazzy"' in body


def test_cmd_vel_publisher_named_and_publishes_twist():
    assert "`_cmd_vel_pub` publisher in `ROS2Adapter.__init__`" in DOC
    cls = BRIDGE.split("class ROS2Adapter(", 1)[1]
    init = cls.split("def __init__(", 1)[1].split("\n        def ", 1)[0]
    assert re.search(r"self\._cmd_vel_pub = self\._node\.create_publisher\(\s*Twist,", init)
