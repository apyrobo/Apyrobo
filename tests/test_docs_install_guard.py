"""Pages that tell a reader to run commands newer than the PyPI release must say how to get them.

``apyrobo mcp``, ``apyrobo conformance`` and ``apyrobo init ... --adapter`` are not in
apyrobo 4.0.0 on PyPI. A page that shows one of them as a command, with only
``pip install apyrobo`` nearby, fails for a new user with "invalid choice". Each such
page must show the git install form or link to the install note in docs/mcp.md.

Flip ``INSTALL_MARKERS`` to the PyPI form once a release with these commands is out.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

INSTALL_MARKERS = (
    "git+https://github.com/apyrobo/Apyrobo",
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
)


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
    assert not COMMAND.search("apyrobo serve")


def test_allow_list_entries_exist() -> None:
    for rel in ALLOWED:
        assert (ROOT / rel).is_file(), f"{rel} is allow-listed but no longer exists"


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
