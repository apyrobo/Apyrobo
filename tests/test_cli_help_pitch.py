"""apyrobo --help opens with what apyrobo is: a safety layer between AI agents and robots."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _help() -> str:
    out = subprocess.run(
        [sys.executable, "-m", "apyrobo.cli", "--help"],
        capture_output=True, text=True, timeout=60, cwd=ROOT,
    )
    assert out.returncode == 0, out.stderr
    return " ".join(out.stdout.split())


def test_help_names_the_safety_layer_and_mcp():
    text = _help()
    assert "safety layer between AI agents and robots" in text
    assert "MCP server" in text
    assert "orchestration layer" not in text


def test_help_matches_pyproject_description():
    pyproject = (ROOT / "pyproject.toml").read_text()
    description = re.search(r'^description = "([^"]+)"', pyproject, re.M).group(1)
    first_clause = description.split(":")[0].lower()
    assert first_clause in _help().lower()


def test_help_points_at_a_command_that_exists():
    assert "Start with: apyrobo mcp selftest" in _help()
    out = subprocess.run(
        [sys.executable, "-m", "apyrobo.cli", "mcp", "selftest", "--help"],
        capture_output=True, text=True, timeout=60, cwd=ROOT,
    )
    assert out.returncode == 0, out.stderr
