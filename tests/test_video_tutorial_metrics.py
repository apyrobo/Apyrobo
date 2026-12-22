"""The observability block in docs/video_tutorial.md prints the metrics it says."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from apyrobo.observability import clear_event_handlers

ROOT = Path(__file__).resolve().parents[1]
PYTHON_BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)
COMMENTED_METRIC = re.compile(r"^# (apyrobo_\w+(?:\{[^}]*\})?) (\S+)$", re.MULTILINE)


def _observability_block() -> str:
    text = (ROOT / "docs" / "video_tutorial.md").read_text(encoding="utf-8")
    blocks = [b for b in PYTHON_BLOCK.findall(text) if "MetricsCollector" in b]
    assert len(blocks) == 1
    return blocks[0]


@pytest.fixture(autouse=True)
def _no_leftover_handlers():
    clear_event_handlers()
    yield
    clear_event_handlers()


def test_every_metric_the_tutorial_shows_is_printed(tmp_path, monkeypatch, capsys):
    block = _observability_block()
    shown = COMMENTED_METRIC.findall(block)
    assert len(shown) >= 3

    monkeypatch.chdir(tmp_path)  # the block writes robot_state.db
    exec(compile(block, "video_tutorial.md", "exec"), {})
    printed = dict(
        line.rsplit(" ", 1)
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("apyrobo_")
    )

    for name, value in shown:
        assert name in printed, f"{name} is not in the printed metrics"
        if "_total" in name:
            assert float(printed[name]) == float(value)


def test_the_persistence_half_keeps_the_task_for_recovery(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    exec(compile(_observability_block(), "video_tutorial.md", "exec"), {})

    from apyrobo.persistence import SQLiteStateStore

    store = SQLiteStateStore(str(tmp_path / "robot_state.db"))
    assert [t.task_id for t in store.get_interrupted_tasks()] == ["task_001"]
