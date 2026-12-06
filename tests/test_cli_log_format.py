"""CLI warnings read as 'apyrobo: warning: <message>' on stderr.

Logging's default format printed 'WARNING:apyrobo.safety.enforcer:...' in the
middle of test-skill reports and execute output. -v keeps that format (module
names help when debugging); stdout is unchanged either way.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CLAMPED_RUN = [
    "test-skill", "navigate_to",
    "--params", '{"x": 1, "y": 2, "speed": 3}',
]


def _run(*extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "apyrobo.cli", *extra, *CLAMPED_RUN],
        capture_output=True, text=True, timeout=120, cwd=ROOT,
    )


def test_clamp_warning_uses_short_form_on_stderr() -> None:
    proc = _run()
    assert proc.returncode == 0, proc.stderr
    assert (
        "apyrobo: warning: SAFETY: Speed clamped from 3.00 to 1.50 m/s"
        in proc.stderr
    )
    assert "WARNING:apyrobo" not in proc.stderr


def test_stdout_carries_only_the_report() -> None:
    proc = _run()
    assert proc.returncode == 0, proc.stderr
    assert "Passed: 1/1" in proc.stdout
    assert "Speed clamped" not in proc.stdout
    assert "apyrobo: warning" not in proc.stdout


def test_verbose_keeps_module_names() -> None:
    proc = _run("-v")
    assert proc.returncode == 0, proc.stderr
    assert (
        "WARNING:apyrobo.safety.enforcer:SAFETY: Speed clamped" in proc.stderr
    )
    assert "apyrobo: warning:" not in proc.stderr


def test_formatter_lowercases_level_and_keeps_exception() -> None:
    from apyrobo.cli import _ShortLogFormatter

    try:
        raise RuntimeError("boom")
    except RuntimeError:
        record = logging.getLogger("apyrobo.x").makeRecord(
            "apyrobo.x", logging.ERROR, __file__, 1, "failed: %s", ("io",),
            sys.exc_info(),
        )
    text = _ShortLogFormatter().format(record)
    assert text.startswith("apyrobo: error: failed: io\n")
    assert "RuntimeError: boom" in text
