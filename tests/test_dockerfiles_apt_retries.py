"""The ROS 2 CI images retry apt downloads.

A short outage of archive.ubuntu.com or packages.ros.org used to fail the
image build ("Err: ... InRelease", then "has no installation candidate")
before any test ran. Every ``apt-get update`` and ``apt-get install`` in the
three images the ROS 2 jobs build must carry ``Acquire::Retries`` and an
HTTP timeout so such an outage is retried instead.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

DOCKER_DIR = Path(__file__).resolve().parent.parent / "docker"
CI_IMAGES = ["Dockerfile.integration", "Dockerfile.gazebo", "Dockerfile.gz-jazzy"]


def _run_commands(text: str) -> list[str]:
    """Return each RUN instruction with line continuations joined."""
    logical: list[str] = []
    current = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not current and (not line or line.startswith("#")):
            continue
        if current and line.startswith("#"):
            continue
        if line.endswith("\\"):
            current += line[:-1] + " "
            continue
        current += line
        logical.append(current)
        current = ""
    if current:
        logical.append(current)
    return [cmd[4:] for cmd in logical if cmd.upper().startswith("RUN ")]


def _apt_calls(text: str) -> list[str]:
    calls: list[str] = []
    for cmd in _run_commands(text):
        for part in re.split(r"&&|;|\|\|", cmd):
            part = " ".join(part.split())
            if re.match(r"^apt-get\b", part) and re.search(r"\b(update|install)\b", part):
                calls.append(part)
    return calls


@pytest.mark.parametrize("name", CI_IMAGES)
def test_every_apt_update_and_install_retries(name: str) -> None:
    text = (DOCKER_DIR / name).read_text(encoding="utf-8")
    calls = _apt_calls(text)
    assert calls, f"{name}: no apt-get update/install found; test parser out of date?"
    for call in calls:
        assert re.search(r"Acquire::Retries=\d+", call), f"{name}: no retries in: {call}"
        assert re.search(r"Acquire::http::Timeout=\d+", call), f"{name}: no timeout in: {call}"


def test_parser_sees_a_plain_apt_call() -> None:
    sample = "FROM x\nRUN apt-get update && apt-get install -y \\\n    curl\n"
    calls = _apt_calls(sample)
    assert calls == ["apt-get update", "apt-get install -y curl"]
    assert not any("Acquire::Retries" in c for c in calls)
