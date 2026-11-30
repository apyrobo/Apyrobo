"""What a new user sees after `apyrobo init`, `apyrobo tutorial` and `test-skill --help`.

- `apyrobo skills` lists skills from installed skill packages (the
  apyrobo.skills entry points `apyrobo test-skill` already loads), not only
  the built-ins.
- `apyrobo test-skill --help` names a skill that exists, and the not-found
  error lists the skill IDs that do.
- `apyrobo tutorial` points to `apyrobo mcp selftest`.

A package is "installed" by putting it and a dist-info folder with an
apyrobo.skills entry point on PYTHONPATH, as in test_cli_test_skill_packages.py.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import textwrap
from pathlib import Path

from apyrobo.cli import cmd_tutorial

_SKILLS = """\
    from apyrobo.skills.decorators import skill

    @skill(description="Wave at the visitor", capability="custom")
    def wave_hello(times: int = 1) -> bool:
        return True
"""

_REGISTER = """\
    from . import skills  # noqa: F401  (runs the @skill decorators)

    def register() -> None:
        from apyrobo.skills.library import SkillLibrary
        SkillLibrary.from_decorated()
"""


def _install(site: Path, module: str) -> None:
    pkg = site / module
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(textwrap.dedent(_REGISTER), encoding="utf-8")
    (pkg / "skills.py").write_text(textwrap.dedent(_SKILLS), encoding="utf-8")
    dist = site / f"{module}-0.1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {module}\nVersion: 0.1.0\n", encoding="utf-8",
    )
    (dist / "entry_points.txt").write_text(
        f"[apyrobo.skills]\n{module} = {module}:register\n", encoding="utf-8",
    )


def _run(cwd: Path, *argv: str, site: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if site is not None:
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (str(site), env.get("PYTHONPATH", "")) if p
        )
    return subprocess.run(
        [sys.executable, "-m", "apyrobo", *argv],
        cwd=cwd, capture_output=True, text=True, timeout=120, env=env,
    )


def test_skills_lists_an_installed_package_skill(tmp_path):
    site = tmp_path / "site"
    _install(site, "my_robot")
    proc = _run(tmp_path, "skills", site=site)
    assert proc.returncode == 0, proc.stderr
    assert "Built-in Skills:" in proc.stdout
    assert "Installed skill packages: my_robot" in proc.stdout
    assert "  wave_hello" in proc.stdout
    assert "Wave at the visitor" in proc.stdout


def test_skills_without_packages_shows_only_builtins(tmp_path):
    proc = _run(tmp_path, "skills")
    assert proc.returncode == 0, proc.stderr
    assert "Built-in Skills:" in proc.stdout
    assert "Installed skill packages" not in proc.stdout
    assert "wave_hello" not in proc.stdout


def test_test_skill_help_names_a_real_skill(tmp_path):
    proc = _run(tmp_path, "test-skill", "--help")
    assert proc.returncode == 0, proc.stderr
    assert "move_to" not in proc.stdout
    assert "navigate_to" in proc.stdout


def test_the_help_example_runs(tmp_path):
    proc = _run(tmp_path, "test-skill", "navigate_to", "--params", '{"x": 1, "y": 2}')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Passed: 1/1" in proc.stdout


def test_unknown_skill_error_lists_known_ids(tmp_path):
    proc = _run(tmp_path, "test-skill", "move_to")
    assert proc.returncode != 0
    assert "'move_to' not found" in proc.stderr
    known = next(line for line in proc.stderr.splitlines() if line.startswith("Known skill IDs:"))
    assert "navigate_to" in known
    assert "move_to" not in known
    assert "apyrobo skills" in proc.stderr


def test_unknown_skill_error_lists_installed_skills(tmp_path):
    site = tmp_path / "site"
    _install(site, "my_robot")
    proc = _run(tmp_path, "test-skill", "wave_helo", site=site)
    assert proc.returncode != 0
    assert "wave_hello" in proc.stderr


def test_tutorial_points_to_mcp_selftest(capsys):
    cmd_tutorial(argparse.Namespace(non_interactive=True))
    out = capsys.readouterr().out
    explore = out[out.index("Explore further:"):]
    assert "apyrobo mcp selftest --max-speed 0.5 --no-go 2,2,4,4" in explore
