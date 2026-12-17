"""The ROS 2 CI images retry apt downloads.

A short outage of archive.ubuntu.com or packages.ros.org used to fail the
image build ("Err: ... InRelease", then "has no installation candidate")
before any test ran. Every ``apt-get update`` and ``apt-get install`` in the
three images the ROS 2 jobs build must carry ``Acquire::Retries`` and an
HTTP timeout so such an outage is retried instead.

Those retries ask for the same file again, so they do not help while a mirror is
mid-sync and its index and packages disagree. The update and the install
therefore run in a loop that pauses in between; the tests below run that loop
with a fake ``apt-get`` and ``sleep``.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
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


FAKE = """#!/bin/sh
echo "{name} $*" >> "$FAKE_LOG"
{body}
"""

# Fails the install until it has been asked for as often as $FAKE_FAILS says.
APT_GET = """
case " $* " in
  *" install "*)
    echo x >> "$FAKE_LOG.installs"
    [ "$(wc -l < "$FAKE_LOG.installs")" -gt "$FAKE_FAILS" ] || exit 100 ;;
esac
"""


def _run_apt_step(name: str, tmp_path: Path, fails: int) -> tuple[int, list[str]]:
    """Run the image's apt step with fake commands; return exit code and calls."""
    text = (DOCKER_DIR / name).read_text(encoding="utf-8")
    steps = [cmd for cmd in _run_commands(text) if "apt-get" in cmd]
    assert len(steps) == 1, f"{name}: expected one RUN with apt-get"
    sh = shutil.which("sh")
    assert sh is not None
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # rm is faked too, so the test never touches this machine's apt lists.
    for tool, body in {"apt-get": APT_GET, "sleep": "", "rm": ""}.items():
        fake = bin_dir / tool
        fake.write_text(FAKE.format(name=tool, body=body), encoding="utf-8")
        fake.chmod(0o755)
    log = tmp_path / "calls"
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "FAKE_LOG": str(log),
        "FAKE_FAILS": str(fails),
    }
    done = subprocess.run([sh, "-c", steps[0]], env=env, timeout=30, check=False)
    return done.returncode, log.read_text(encoding="utf-8").splitlines()


def _kinds(calls: list[str]) -> list[str]:
    """Reduce the calls to update, install and the pauses, in order."""
    kinds = []
    for call in calls:
        if call.startswith("sleep "):
            kinds.append(call)
        elif call.startswith("apt-get "):
            kinds.append("install" if " install " in call else "update")
    return kinds


@pytest.mark.skipif(os.name == "nt", reason="the step is a POSIX shell script")
@pytest.mark.parametrize("name", CI_IMAGES)
class TestAptStepOutlastsAMirrorSync:
    def test_no_pause_when_the_first_try_works(self, name: str, tmp_path: Path) -> None:
        code, calls = _run_apt_step(name, tmp_path, fails=0)
        assert code == 0
        assert _kinds(calls) == ["update", "install"]
        assert calls[-1].startswith("rm "), "the apt lists must not stay in the image"

    def test_a_failed_install_updates_again_after_a_pause(
        self, name: str, tmp_path: Path
    ) -> None:
        code, calls = _run_apt_step(name, tmp_path, fails=2)
        assert code == 0
        assert _kinds(calls) == [
            "update", "install", "sleep 30",
            "update", "install", "sleep 60",
            "update", "install",
        ]

    def test_the_build_still_fails_when_apt_never_works(
        self, name: str, tmp_path: Path
    ) -> None:
        code, calls = _run_apt_step(name, tmp_path, fails=99)
        assert code != 0
        kinds = _kinds(calls)
        assert kinds.count("install") == 4
        assert kinds[-1] == "install", "no pause after the last try"
