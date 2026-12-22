"""The Claude Desktop bundle must not pack Python bytecode.

tests/test_mcpb_bundle.py imports packaging/mcpb/src/server.py, which writes
src/__pycache__/server.cpython-3XX.pyc. ``mcpb pack`` packs every file in the
folder unless .mcpbignore names it, so a bundle packed after a test run
shipped that cache (seen with @anthropic-ai/mcpb pack: 5 files, one a .pyc).
"""
from __future__ import annotations

import fnmatch
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent.parent / "packaging" / "mcpb"


def _patterns() -> list[str]:
    ignore = BUNDLE / ".mcpbignore"
    assert ignore.is_file(), "packaging/mcpb/.mcpbignore is missing"
    return [
        line.strip()
        for line in ignore.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _ignored(rel_path: str, patterns: list[str]) -> bool:
    parts = rel_path.split("/")
    for pattern in patterns:
        if pattern.endswith("/"):
            if pattern.rstrip("/") in parts[:-1]:
                return True
        elif fnmatch.fnmatch(parts[-1], pattern):
            return True
    return False


def test_bytecode_cache_is_ignored():
    patterns = _patterns()
    assert _ignored("src/__pycache__/server.cpython-313.pyc", patterns)
    assert _ignored("src/server.pyc", patterns)


def test_bundle_sources_are_not_ignored():
    patterns = _patterns()
    for rel in ("manifest.json", "pyproject.toml", "README.md", "src/server.py"):
        assert (BUNDLE / rel).is_file()
        assert not _ignored(rel, patterns), rel
