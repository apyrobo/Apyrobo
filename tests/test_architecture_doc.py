"""docs/architecture.md: the module map names real modules and classes, MCP first."""

from __future__ import annotations

import importlib
import re
from pathlib import Path

DOC = Path(__file__).resolve().parent.parent / "docs" / "architecture.md"


def _module_rows() -> list[tuple[str, list[str]]]:
    text = DOC.read_text(encoding="utf-8")
    section = text.split("## Module Map", 1)[1].split("\n## ", 1)[0]
    rows = []
    for line in section.splitlines():
        if not line.startswith("| `"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        module = re.match(r"`([\w/.]+)`", cells[0]).group(1)
        names = re.findall(r"`(\w+)(?:\(\))?`", cells[2])
        rows.append((module, names))
    return rows


def _import_path(module: str) -> str:
    return "apyrobo." + module.rstrip("/").removesuffix(".py").replace("/", ".")


def test_every_class_in_the_module_map_lives_in_its_module():
    rows = _module_rows()
    assert rows
    for module, names in rows:
        mod = importlib.import_module(_import_path(module))
        for name in names:
            found = hasattr(mod, name) or any(
                hasattr(importlib.import_module(f"{mod.__name__}.{sub}"), name)
                for sub in _submodules(mod)
            )
            assert found, (module, name)


def _submodules(mod) -> list[str]:
    path = getattr(mod, "__path__", None)
    if not path:
        return []
    return sorted(p.stem for p in Path(path[0]).glob("*.py") if p.stem != "__init__")


def test_the_module_map_lists_the_mcp_server_and_the_task_bus():
    modules = [m for m, _ in _module_rows()]
    assert modules[0] == "mcp_server.py"
    assert "coordination/" in modules
    names = dict(_module_rows())
    assert {"MCPServer", "RobotToolbox", "build_server"} <= set(names["mcp_server.py"])
    assert {"TaskBus", "MultiAgentCoordinator"} <= set(names["coordination/"])
