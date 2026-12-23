"""ros2:// health_options: the monitor connect() builds takes the user's settings.

docs/TURTLEBOT4.md "Customising the monitor" used to build a ConnectionHealth
next to an adapter started with auto_health=False. The adapter only feeds
/odom to its own monitor, so that one reported a healthy robot lost after
timeout_seconds. Settings now go in through health_options.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

# Importing the mocked bridge module installs the ROS 2 sys.modules mocks.
from tests.test_ros2_bridge_mocked import _build_adapter, bridge_module

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "TURTLEBOT4.md"

OPTIONS = {
    "timeout_seconds": 3.0,
    "backoff_base": 0.5,
    "backoff_max": 20.0,
    "max_retries": 10,
}


def _odom_msg(x: float = 1.0, y: float = 2.0):
    pose = SimpleNamespace(
        position=SimpleNamespace(x=x, y=y, z=0.0),
        orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
    )
    return SimpleNamespace(child_frame_id="base_link", pose=SimpleNamespace(pose=pose))


def test_connect_builds_the_monitor_with_health_options():
    adapter, _ = _build_adapter(health_options=OPTIONS)
    adapter.connect()
    try:
        health = adapter.health
        assert health is not None
        assert health._adapter is adapter
        assert health._timeout_seconds == 3.0
        assert health._backoff_base == 0.5
        assert health._backoff_max == 20.0
        assert health._max_retries == 10
    finally:
        adapter.disconnect()


def test_odom_feeds_the_configured_monitor():
    adapter, _ = _build_adapter(health_options=OPTIONS)
    adapter._tf_buffer = None
    adapter.connect()
    try:
        health = adapter.health
        with health._lock:
            health._last_odom_time = 0.0
        adapter._odom_callback(_odom_msg())
        with health._lock:
            assert health._last_odom_time > 0.0
    finally:
        adapter.disconnect()


def test_defaults_unchanged_without_health_options():
    adapter, _ = _build_adapter()
    adapter.connect()
    try:
        assert adapter.health._timeout_seconds == 5.0
        assert adapter.health._max_retries is None
    finally:
        adapter.disconnect()


@pytest.mark.parametrize(
    "bad, match",
    [
        ({"timeout": 3.0}, r"unknown health_options \['timeout'\]"),
        ([("timeout_seconds", 3.0)], "health_options must be a dict"),
    ],
)
def test_bad_health_options_are_refused(bad, match):
    with pytest.raises(ValueError, match=match):
        _build_adapter(health_options=bad)


def _section(title: str) -> str:
    text = DOC.read_text(encoding="utf-8")
    start = text.index(f"### {title}")
    end = text.index("\n### ", start + 1)
    return text[start:end]


def test_doc_customising_uses_health_options_the_adapter_accepts():
    section = _section("Customising the monitor")
    code = re.findall(r"```python\n(.*?)```", section, re.S)
    assert code, "Customising the monitor has no python block"
    block = "\n".join(code)
    assert "ConnectionHealth(" not in block
    assert "auto_health=False" not in block
    match = re.search(r"health_options=(\{.*?\})", block, re.S)
    assert match, "the example does not pass health_options"
    options = ast.literal_eval(match.group(1))
    assert set(options) <= set(bridge_module.HEALTH_OPTION_NAMES)
    for name in bridge_module.HEALTH_OPTION_NAMES:
        assert f"`{name}`" in section
