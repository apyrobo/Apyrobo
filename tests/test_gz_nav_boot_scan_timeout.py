"""gz_nav_boot.sh must give collision_monitor's scan source a timeout above the
lidar's scan period.

TurtleBot3's Jazzy burger.yaml sets the scan source's source_timeout to 0.2 s,
which equals the period of the burger's 5 Hz lidar (TurtleBot3's Jazzy
model.sdf). With
no margin every scan goes stale just before the next one arrives, and
collision_monitor stops the robot over and over (~100 stops per
START -> GOAL -> START trip on the gz-jazzy-nav profile).
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

INTEGRATION = Path(__file__).resolve().parent / "integration"
BOOT = INTEGRATION / "gz_nav_boot.sh"
# hls_lfcd_lds <update_rate> in turtlebot3_gazebo's Jazzy burger model.sdf.
LIDAR_HZ = 5.0

# The collision_monitor block of TurtleBot3's Jazzy burger.yaml as shipped
# (ros-jazzy-turtlebot3-navigation2), trimmed to the lines the boot script's
# sed touches.
BURGER_EXCERPT = """\
collision_monitor:
  ros__parameters:
    source_timeout: 5.0
    enable_stamped_cmd_vel: true
    observation_sources: ["scan"]
    scan:
      source_timeout: 0.2
      type: "scan"
      topic: "/scan"
"""


def _boot_timeout() -> float:
    m = re.search(r"^SCAN_SOURCE_TIMEOUT=([0-9.]+)$", BOOT.read_text(), re.M)
    assert m, "gz_nav_boot.sh no longer sets SCAN_SOURCE_TIMEOUT"
    return float(m.group(1))


def test_scan_timeout_leaves_margin_over_the_lidar_period():
    # At least two scan periods, so one late scan does not stop the robot.
    assert _boot_timeout() >= 2 / LIDAR_HZ


def test_boot_sed_rewrites_only_the_scan_source_timeout(tmp_path):
    src = tmp_path / "burger.yaml"
    src.write_text(BURGER_EXCERPT)
    text = BOOT.read_text()
    start = text.index("SCAN_SOURCE_TIMEOUT=")
    end = text.index('"$PARAMS_SRC" > "$PARAMS"') + len('"$PARAMS_SRC" > "$PARAMS"')
    snippet = text[start:end]
    out = tmp_path / "out.yaml"
    script = f'PARAMS_SRC="{src}"\n' + snippet.replace("$(mktemp --suffix=.yaml)", f'"{out}"')
    subprocess.run(["bash", "-c", script], check=True)
    result = out.read_text()
    raw = re.search(r"^SCAN_SOURCE_TIMEOUT=([0-9.]+)$", text, re.M).group(1)
    assert f"      source_timeout: {raw}\n" in result
    assert "      source_timeout: 0.2" not in result
    # The node-level timeout and the cmd_vel patch stay as they were.
    assert "    source_timeout: 5.0" in result
    assert "enable_stamped_cmd_vel: false" in result
