"""The CPU torch install line for the LeRobot example stays inside lerobot's range.

lerobot 0.7 requires torch<2.16 and torchvision<0.30. Without those caps the
CPU index serves torch 2.16, and ``pip install -e ".[lerobot]"`` then replaces
it with the CUDA build from PyPI, about 3 GB a CPU-only user did not ask for.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CPU_INDEX = "download.pytorch.org/whl/cpu"
FILES = ["examples/08_lerobot_checkpoint.py", "docs/policy_skills.md"]


def _install_lines(rel: str) -> list[str]:
    text = (ROOT / rel).read_text(encoding="utf-8")
    return [line for line in text.splitlines() if CPU_INDEX in line]


def test_the_lerobot_extra_is_still_0_7() -> None:
    # The caps below are lerobot 0.7's. If the extra moves to another
    # lerobot, look up its torch range and update the caps and this test.
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'lerobot = \["lerobot>=0\.7,<0\.8;', pyproject)


def test_every_cpu_install_line_caps_torch_and_torchvision() -> None:
    seen = 0
    for rel in FILES:
        for line in _install_lines(rel):
            seen += 1
            assert '"torch<2.16"' in line, f"{rel}: {line.strip()}"
            assert '"torchvision<0.30"' in line, f"{rel}: {line.strip()}"
    # The example's docstring, its missing-LeRobot hint and the docs page.
    assert seen == 3
