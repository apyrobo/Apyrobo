"""The README Quick Start must run as written, on the bare install.

The Install section says everything in the Quick Start works with
``pip install apyrobo`` (no extras), so each ``python`` block under
"## Quick Start" is run in a fresh interpreter with ``litellm`` made
unimportable, as on a bare install. The other checks keep the README's
counts and labels in line with what is in the repo.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
_BARE = "import sys\nsys.modules['litellm'] = None\n"


def _section(heading: str) -> str:
    assert f"\n{heading}" in README, f"README.md has no {heading!r} section"
    return README.split(f"\n{heading}", 1)[1].split("\n## ", 1)[0]


QUICK_START_BLOCKS = re.findall(r"```python\n(.*?)```", _section("## Quick Start"), re.S)


def test_the_quick_start_has_python_blocks():
    assert len(QUICK_START_BLOCKS) >= 5


@pytest.mark.parametrize("block", QUICK_START_BLOCKS, ids=lambda b: b.splitlines()[0][:40])
def test_each_quick_start_block_runs_on_the_bare_install(block):
    run = subprocess.run(
        [sys.executable, "-c", _BARE + block],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert run.returncode == 0, run.stdout + run.stderr


def test_the_profile_snippet_builds_the_string_litellm_model_gives():
    from apyrobo.profiles import get_profile

    profile = get_profile("jetson-orin")
    assert f"{profile.llm_provider}/{profile.llm_model}" == profile.litellm_model
    snippet = _section("## Quick Start").split("### Compute Profiles", 1)[1]
    assert 'model=f"{profile.llm_provider}/{profile.llm_model}"' in snippet


def test_the_install_section_says_pip_gives_the_older_release():
    install = _section("## Quick Start").split("### Install", 1)[1].split("\n### ", 1)[0]
    assert "4.0.0" in install
    assert "pip install git+https://github.com/apyrobo/Apyrobo" in install


def test_the_demo_count_matches_the_demo_table():
    section = _section("## See It In Action")
    words = {"Three": 3, "Four": 4, "Five": 5, "Six": 6, "Seven": 7}
    said = re.search(r"\b(Three|Four|Five|Six|Seven) demos\b", section)
    assert said, "See It In Action should say how many demos it lists"
    rows = [ln for ln in section.splitlines() if ln.startswith("| ") and "`python " in ln]
    assert words[said.group(1)] == len(rows)


def test_the_test_count_is_not_an_undercount():
    said = re.search(r"tests/\s+# (\d+)\+ pytest tests", README)
    assert said, "Project Structure should describe tests/"
    found = sum(
        len(re.findall(r"^\s*(?:async )?def test_", p.read_text(encoding="utf-8"), re.M))
        for p in (ROOT / "tests").rglob("test_*.py")
    )
    assert found >= int(said.group(1))


def test_the_comparison_link_names_the_mcp_server_comparison():
    row = next(
        ln for ln in README.splitlines() if ln.startswith("|") and "(docs/comparison.md)" in ln
    )
    assert "MCP server" in row
    comparison = (ROOT / "docs" / "comparison.md").read_text(encoding="utf-8")
    assert "Which robot MCP server fits you" in comparison


def test_the_try_it_block_links_the_injected_instruction_example():
    try_it = _section("### Try it in 60 seconds")
    assert "(examples/07_injected_instruction.py)" in try_it
    assert (ROOT / "examples" / "07_injected_instruction.py").is_file()
