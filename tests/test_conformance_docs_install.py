"""The conformance docs must install a build that has `apyrobo conformance`.

PyPI's latest apyrobo (4.0.0) has no ``apyrobo conformance``, so an install
line of the plain ``pip install 'apyrobo[conformance]'`` form fails on the
next command. Until a newer release is on PyPI, every install line in
docs/conformance.md and docs/conformance_results.md installs from GitHub,
keeps its extras, and the page says why.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "docs" / "conformance.md", ROOT / "docs" / "conformance_results.md"]
GIT_URL = "git+https://github.com/apyrobo/Apyrobo"


def _install_lines(doc: Path) -> list[str]:
    lines = []
    for block in re.findall(r"```bash\n(.*?)```", doc.read_text(encoding="utf-8"), re.S):
        for raw in block.splitlines():
            line = raw.strip().lstrip("#").strip().split("  #", 1)[0].strip()
            if line.startswith("pip install") and "apyrobo" in line:
                lines.append(line)
    return lines


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_every_install_line_is_the_git_form(doc: Path) -> None:
    lines = _install_lines(doc)
    assert lines, f"{doc.name} has no pip install line"
    for line in lines:
        spec = line[len("pip install"):].strip().strip("'\"")
        req = Requirement(spec)
        assert req.name == "apyrobo", line
        assert req.url == GIT_URL, f"PyPI 4.0.0 has no 'apyrobo conformance': {line}"
        assert "conformance" in req.extras, line


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_doc_says_why_it_installs_from_github(doc: Path) -> None:
    text = " ".join(doc.read_text(encoding="utf-8").split())
    assert "release (4.0.0) has no `apyrobo conformance`" in text
