"""docs/first-real-robot.md must install a build that has ``apyrobo mcp``.

PyPI's latest apyrobo (4.0.0) has no ``apyrobo mcp``, so the guide's first
``apyrobo`` command fails unless an earlier step installs from GitHub. The
install happens on the robot, in a venv that can see ROS 2's ``rclpy``.
"""

from __future__ import annotations

import re
from pathlib import Path

DOC = Path(__file__).resolve().parents[1] / "docs" / "first-real-robot.md"
TEXT = DOC.read_text(encoding="utf-8")
GIT_INSTALL = 'pip install "git+https://github.com/apyrobo/Apyrobo"'


def _bash_lines() -> list[str]:
    lines: list[str] = []
    for block in re.findall(r"```bash\n(.*?)```", TEXT, flags=re.S):
        lines += [line.strip() for line in block.splitlines() if line.strip()]
    return lines


def test_git_install_comes_before_the_first_apyrobo_command() -> None:
    lines = _bash_lines()
    first_apyrobo = next(i for i, line in enumerate(lines) if line.startswith("apyrobo "))
    installs = [i for i, line in enumerate(lines) if line.startswith("pip install")]
    assert installs, "docs/first-real-robot.md has no install line"
    assert installs[0] < first_apyrobo
    assert lines[installs[0]] == GIT_INSTALL


def test_no_bare_pypi_install() -> None:
    for line in _bash_lines():
        assert line != "pip install apyrobo", (
            "pip install apyrobo gives PyPI 4.0.0, which has no 'apyrobo mcp'"
        )


def test_install_step_says_why_and_keeps_ros_visible() -> None:
    section = TEXT.split("## 3. Install APYROBO on the robot", 1)[1].split("\n## ", 1)[0]
    assert "4.0.0" in section and "apyrobo mcp" in section
    assert "--system-site-packages" in section
    assert "source /opt/ros/" in section


def test_step_numbers_run_in_order() -> None:
    numbers = [int(n) for n in re.findall(r"^## (\d+)\. ", TEXT, flags=re.M)]
    assert numbers == list(range(1, len(numbers) + 1))
