"""apyrobo config shows a config that only Python code reads: apyrobo mcp,
execute and plan take their robot and limits from their own flags. The
command says so on stderr (stdout stays pipeable YAML) and names the flag
that does limit motion, with the config's own max_speed."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import yaml


def _run(cmd: list[str], cwd: Path, env_extra: dict[str, str] | None = None):
    env = {k: v for k, v in os.environ.items() if k != "APYROBO_CONFIG"}
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, "-m", "apyrobo", *cmd],
        cwd=cwd, env=env, capture_output=True, text=True, timeout=60,
    )


def test_generate_stdout_is_only_yaml_and_note_on_stderr(tmp_path: Path) -> None:
    proc = _run(["config", "--generate"], tmp_path)
    assert proc.returncode == 0, proc.stderr
    data = yaml.safe_load(proc.stdout)
    assert data["safety"]["max_speed"] == 1.5
    assert "Note" not in proc.stdout
    assert "apyrobo mcp, execute and plan do not read this config" in proc.stderr
    assert "apyrobo mcp --max-speed 1.5" in proc.stderr


def test_file_note_names_the_files_own_max_speed(tmp_path: Path) -> None:
    (tmp_path / "lab.yaml").write_text("safety:\n  max_speed: 0.3\n")
    proc = _run(["config", "--file", "lab.yaml"], tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "max_speed: 0.3" in proc.stdout
    assert "do not read this config" in proc.stderr
    assert "apyrobo mcp --max-speed 0.3" in proc.stderr
    assert "apyrobo execute --max-speed 0.3" in proc.stderr


def test_auto_found_config_gets_the_note(tmp_path: Path) -> None:
    (tmp_path / "apyrobo.yaml").write_text("safety:\n  max_speed: 0.2\n")
    proc = _run(["config"], tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "apyrobo mcp --max-speed 0.2" in proc.stderr


def test_the_note_is_true_execute_ignores_the_config(tmp_path: Path) -> None:
    # The claim the note makes: a config in the working directory does not
    # set the speed apyrobo execute drives at; its --max-speed does.
    (tmp_path / "apyrobo.yaml").write_text(
        "robot:\n  uri: mock://fromconfig\nsafety:\n  max_speed: 0.1\n"
    )
    proc = _run(["execute", "go to (1, 0)", "--robot", "mock://tb"], tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Robot:      tb" in proc.stdout
    assert "fromconfig" not in proc.stdout


def test_config_help_says_mcp_does_not_read_it(tmp_path: Path) -> None:
    proc = _run(["--help"], tmp_path)
    assert proc.returncode == 0
    flat = " ".join(proc.stdout.split())
    assert "apyrobo mcp and execute do not read it" in flat
