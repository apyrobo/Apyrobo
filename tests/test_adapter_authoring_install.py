"""docs/adapter_authoring.md must install a build that has the commands it uses.

PyPI's latest apyrobo (4.0.0) has no ``apyrobo init --adapter``,
``apyrobo conformance`` or ``apyrobo mcp``, so a guide that starts with
``pip install apyrobo`` fails on its second command. Until a newer release
is on PyPI, Step 1 installs from GitHub and says why.
"""

from __future__ import annotations

import re
from pathlib import Path

GUIDE = Path(__file__).resolve().parents[1] / "docs" / "adapter_authoring.md"
GIT_INSTALL = "pip install git+https://github.com/apyrobo/Apyrobo"


def _step1_block() -> str:
    text = GUIDE.read_text(encoding="utf-8")
    step1 = text.split("## Step 1", 1)[1].split("\n## ", 1)[0]
    match = re.search(r"```bash\n(.*?)```", step1, re.S)
    assert match, "Step 1 of docs/adapter_authoring.md has no bash block"
    return match.group(1)


def test_step1_installs_from_github_before_init() -> None:
    lines = [line.strip() for line in _step1_block().splitlines() if line.strip()]
    assert lines[0] == GIT_INSTALL
    assert lines[1].startswith("apyrobo init ") and "--adapter" in lines[1]


def test_step1_has_no_bare_pypi_install() -> None:
    for line in _step1_block().splitlines():
        assert line.strip() != "pip install apyrobo", (
            "pip install apyrobo gives PyPI 4.0.0, which has no 'init --adapter'"
        )


def test_guide_says_why_it_installs_from_github() -> None:
    text = GUIDE.read_text(encoding="utf-8")
    step1 = text.split("## Step 1", 1)[1].split("\n## ", 1)[0]
    assert "4.0.0" in step1 and "init --adapter" in step1
