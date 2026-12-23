"""Step 4 of docs/adapter_authoring.md must describe the workflow the scaffold writes.

The guide said the generated workflow "runs exactly this" (pytest plus
conformance with --output). The real ci.yml runs ``pip install -e ".[dev]"``,
pytest and conformance on ``<scheme>://ci`` without --output, and its install
step fails on a fresh runner while the scaffold's apyrobo floor is newer than
PyPI's latest release (4.0.0). The guide now lists the real steps and the
GitHub install line to add until then.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from apyrobo.cli import _scaffold_apyrobo_floor, cmd_init

GUIDE = Path(__file__).resolve().parents[1] / "docs" / "adapter_authoring.md"
GIT_INSTALL = "pip install git+https://github.com/apyrobo/Apyrobo"


def _step4() -> str:
    text = GUIDE.read_text(encoding="utf-8")
    return text.split("## Step 4", 1)[1].split("\n## ", 1)[0]


def _generated_run_steps(tmp_path: Path) -> list[str]:
    out = tmp_path / "acme"
    cmd_init(argparse.Namespace(
        name="acme", adapter=True, description="", author="",
        directory=str(out), force=False,
    ))
    ci = (out / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    return [m.strip() for m in re.findall(r"^\s*- run: (.+)$", ci, re.M)]


def test_step4_names_every_generated_ci_step(tmp_path: Path) -> None:
    steps = _generated_run_steps(tmp_path)
    assert steps, "the scaffold's ci.yml has no run steps"
    section = " ".join(_step4().split())
    for step in steps:
        assert f"`{step}`" in section, f"Step 4 does not name the CI step {step!r}"


def test_step4_does_not_claim_ci_runs_the_local_commands() -> None:
    assert "runs exactly this" not in _step4()


def test_step4_gives_the_github_install_step_while_floor_is_unreleased(tmp_path: Path) -> None:
    steps = _generated_run_steps(tmp_path)
    assert 'pip install -e ".[dev]"' in steps  # installs apyrobo from PyPI
    floor = tuple(int(p) for p in _scaffold_apyrobo_floor().split("."))
    if floor > (4, 0, 0):
        section = _step4()
        assert f"- run: {GIT_INSTALL}" in section
        assert "4.0.0" in section
