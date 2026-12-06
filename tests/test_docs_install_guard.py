"""Pages that tell a reader to run commands newer than the PyPI release must say how to get them.

``apyrobo mcp``, ``apyrobo conformance``, ``apyrobo init ... --adapter`` and
``apyrobo serve --execute`` are not in apyrobo 4.0.0 on PyPI. A page that shows one of
them as a command, with only ``pip install apyrobo`` nearby, fails for a new user with
"invalid choice" or "unrecognized arguments". Each such page must show the git install
form (or a clone of the repo) or link to the install note in docs/mcp.md. A demo whose
own script starts ``apyrobo serve --execute`` counts too, since its README is where the
reader installs.

Flip ``INSTALL_MARKERS`` to the PyPI form once a release with these commands is out.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

INSTALL_MARKERS = (
    "git+https://github.com/apyrobo/Apyrobo",
    "git clone https://github.com/apyrobo/Apyrobo",
    "mcp.md#",
)

# Pages that may show the commands without an install line, each with its reason.
ALLOWED = {
    "docs/announcing_spec_1_0.md": "dated announcement, not a how-to",
    "docs/RELEASING.md": "maintainer-only release steps, run from a checkout",
    "docs/mcp_demo_transcript.md": "generated transcript of examples/05_mcp_safety_demo.py",
}

COMMAND = re.compile(
    r"^\s*(?:\$\s*)?(?:uvx\s+(?:--from\s+\S+\s+)?)?apyrobo\s+(?:mcp|conformance)\b"
    r"|^\s*(?:\$\s*)?apyrobo\s+init\b.*--adapter"
    r"|^\s*(?:\$\s*)?apyrobo\s+serve\b.*--execute"
)

# A demo script that passes --execute as an argument (e.g. spawning apyrobo serve).
SCRIPT_EXECUTE_ARG = re.compile(r"""["']--execute["']""")
SCRIPT_SUFFIXES = {".py", ".mjs", ".js", ".sh"}


def _pages() -> list[Path]:
    pages = [ROOT / "README.md"]
    pages += sorted((ROOT / "docs").rglob("*.md"))
    pages += sorted((ROOT / "demos").glob("*/README.md"))
    return pages


def _commands_in_code_blocks(text: str) -> list[str]:
    found, in_block = [], False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_block = not in_block
            continue
        if in_block and COMMAND.search(line):
            found.append(line.strip())
    return found


def test_command_pattern_matches_the_three_forms() -> None:
    assert COMMAND.search("apyrobo mcp --max-speed 0.5")
    assert COMMAND.search("$ apyrobo conformance mock://x")
    assert COMMAND.search("uvx --from git+https://x apyrobo mcp")
    assert COMMAND.search("apyrobo init acme --adapter")
    assert not COMMAND.search("apyrobo init my-robot")
    assert COMMAND.search("apyrobo serve --robot mock://a --execute")
    assert not COMMAND.search("apyrobo serve")


def test_allow_list_entries_exist() -> None:
    for rel in ALLOWED:
        assert (ROOT / rel).is_file(), f"{rel} is allow-listed but no longer exists"


def _demos_whose_scripts_execute() -> list[Path]:
    demos = []
    for readme in sorted((ROOT / "demos").glob("*/README.md")):
        scripts = [p for p in readme.parent.iterdir() if p.suffix in SCRIPT_SUFFIXES]
        if any(SCRIPT_EXECUTE_ARG.search(p.read_text(encoding="utf-8")) for p in scripts):
            demos.append(readme)
    return demos


def test_script_pattern_finds_the_ts_interop_demo() -> None:
    assert ROOT / "demos/ts_interop/README.md" in _demos_whose_scripts_execute()


@pytest.mark.parametrize(
    "readme", _demos_whose_scripts_execute(), ids=lambda p: str(p.relative_to(ROOT))
)
def test_demo_that_runs_serve_execute_says_how_to_install(readme: Path) -> None:
    text = readme.read_text(encoding="utf-8")
    assert any(marker in text for marker in INSTALL_MARKERS), (
        f"{readme.relative_to(ROOT)}: its script starts apyrobo serve --execute, which the "
        "PyPI release does not have, but the README shows no git install or clone"
    )


@pytest.mark.parametrize("page", _pages(), ids=lambda p: str(p.relative_to(ROOT)))
def test_page_with_new_commands_says_how_to_install(page: Path) -> None:
    rel = page.relative_to(ROOT).as_posix()
    if rel in ALLOWED:
        pytest.skip(ALLOWED[rel])
    text = page.read_text(encoding="utf-8")
    commands = _commands_in_code_blocks(text)
    if not commands:
        return
    assert any(marker in text for marker in INSTALL_MARKERS), (
        f"{rel} shows {commands[0]!r} but neither the git install form "
        "(git+https://github.com/apyrobo/Apyrobo) nor a link to docs/mcp.md's install note; "
        "these commands are not in the PyPI release yet"
    )
