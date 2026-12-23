"""docs/concepts/adapter_pattern.md: its code runs and every scheme it names exists."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from unittest import mock

import apyrobo.core.isaac_adapter  # noqa: F401  (registers isaac_sim://)
import apyrobo.core.unitree_adapter  # noqa: F401  (registers unitree://)
from apyrobo import Robot
from apyrobo.core.adapters import _ADAPTER_REGISTRY

DOC = Path(__file__).resolve().parent.parent / "docs" / "concepts" / "adapter_pattern.md"
PYTHON_BLOCK = re.compile(r"```python\n(.*?)```", re.S)


def _blocks() -> list[str]:
    return PYTHON_BLOCK.findall(DOC.read_text(encoding="utf-8"))


def test_the_runnable_example_drives_the_mock_robot(capsys):
    block = next(b for b in _blocks() if "MockAdapter(" in b)
    namespace: dict = {}
    exec(block, namespace)
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "completed"
    assert namespace["robot"].get_position() == (2.0, 3.0)


def test_the_hardware_swap_block_runs():
    block = next(b for b in _blocks() if "unitree://" in b)
    real_discover = Robot.discover
    discovered: list[str] = []

    def discover(uri: str, *args, **kwargs):
        discovered.append(uri)
        if uri.startswith("ros2://"):  # needs rclpy, not in the unit-test env
            assert "ros2" in _ADAPTER_REGISTRY
            return real_discover("mock://turtlebot4")
        return real_discover(uri, *args, **kwargs)

    namespace: dict = {"Robot": Robot}
    with mock.patch.object(Robot, "discover", side_effect=discover):
        exec(block, namespace)
    assert discovered == ["unitree://go2@192.168.1.10", "ros2://turtlebot4"]
    assert type(namespace["robot"]._adapter).__name__ == "IsaacSimAdapter"


def test_every_scheme_the_doc_names_is_registered():
    text = DOC.read_text(encoding="utf-8")
    schemes = set(re.findall(r"`([a-z_0-9]+)://", text))
    schemes |= set(re.findall(r"\"([a-z_0-9]+)://", text))
    assert {"mock", "ros2", "unitree", "isaac_sim", "gazebo"} <= schemes
    missing = sorted(s for s in schemes if s not in _ADAPTER_REGISTRY)
    assert missing == []


def _table_rows() -> list[list[str]]:
    text = DOC.read_text(encoding="utf-8")
    section = text.split("## Available adapters", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("| `")]
    return [[cell.strip() for cell in row.strip("|").split("|")] for row in rows]


def _shipped_schemes() -> set[str]:
    # A fresh interpreter, so schemes other tests register at import
    # (locktest, zenith, ...) never leak in and the result is order-free.
    code = (
        "import apyrobo, apyrobo.core.isaac_adapter, apyrobo.core.unitree_adapter\n"
        "from apyrobo.core.adapters import _ADAPTER_REGISTRY\n"
        "print(' '.join(sorted(_ADAPTER_REGISTRY)))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    return set(out.split())


def test_the_adapter_table_lists_every_registered_scheme():
    listed = {re.match(r"`([a-z_0-9]+)://", row[0]).group(1) for row in _table_rows()}
    shipped = _shipped_schemes()
    assert "mock" in shipped
    assert sorted(shipped - listed) == []


def test_the_adapter_table_names_each_class_where_it_lives():
    import importlib

    for row in _table_rows():
        scheme = re.match(r"`([a-z_0-9]+)://", row[0]).group(1)
        named = re.match(r"`(\w+)` \(`([\w.]+)`\)", row[1])
        if not named:
            continue
        cls_name, module = named.groups()
        cls = getattr(importlib.import_module(module), cls_name)
        assert _ADAPTER_REGISTRY[scheme] is cls, (scheme, cls_name, module)
