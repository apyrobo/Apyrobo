"""demos/drone_survey/README.md must install a build that has its hardware commands.

PyPI's latest apyrobo (4.0.0) runs ``demo.py`` but has no
``apyrobo init --adapter`` or ``apyrobo conformance``, so the "To run on real
hardware" block installs from GitHub before them and says why, while the
top of the page keeps ``pip install apyrobo`` for the demo itself.
"""

from __future__ import annotations

import re
from pathlib import Path

README = Path(__file__).resolve().parents[1] / "demos" / "drone_survey" / "README.md"
GIT_INSTALL = "pip install git+https://github.com/apyrobo/Apyrobo"


def _hardware_section() -> str:
    text = README.read_text(encoding="utf-8")
    assert "**To run on real hardware:**" in text
    return text.split("**To run on real hardware:**", 1)[1]


def _hardware_block_lines() -> list[str]:
    match = re.search(r"```bash\n(.*?)```", _hardware_section(), re.S)
    assert match, "the hardware section has no bash block"
    return [line.strip() for line in match.group(1).splitlines() if line.strip()]


def test_hardware_block_installs_from_github_before_init() -> None:
    lines = _hardware_block_lines()
    assert lines[0] == GIT_INSTALL
    init = next(i for i, line in enumerate(lines) if line.startswith("apyrobo init "))
    conformance = next(i for i, line in enumerate(lines) if line.startswith("apyrobo conformance "))
    assert 0 < init < conformance


def test_hardware_section_says_why() -> None:
    section = " ".join(_hardware_section().split())
    assert "4.0.0" in section
    assert "init --adapter" in section and "apyrobo conformance" in section


def test_demo_keeps_the_pypi_install() -> None:
    text = README.read_text(encoding="utf-8")
    first = re.search(r"```bash\n(.*?)```", text, re.S)
    assert first and first.group(1).splitlines()[0].strip() == "pip install apyrobo"
