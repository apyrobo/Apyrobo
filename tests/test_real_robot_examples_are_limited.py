"""The Python examples for a real ROS 2 robot must go through the safety layer.

docs/QUICKSTART.md "Connect from Python" and docs/TURTLEBOT4.md step 4 are
the first Python a person runs against a real robot. Each block is run here
with ``mock://`` in place of ``ros2://`` and with a task that asks for 9 m/s,
and the robot must be told no more than the block's own speed limit.
QUICKSTART's block plans with an LLM; here the rule planner stands in, since
no key is available and the safety layer is the same either way.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _block(path: str, heading: str) -> str:
    text = (ROOT / path).read_text(encoding="utf-8")
    assert heading in text, f"{path} has no {heading!r} section"
    section = text.split(heading, 1)[1]
    match = re.search(r"```python\n(.*?)```", section, re.S)
    assert match, f"{path} {heading!r} has no python block"
    return match.group(1)


BLOCKS = {
    "QUICKSTART": _block("docs/QUICKSTART.md", "### Connect from Python"),
    "TURTLEBOT4": _block("docs/TURTLEBOT4.md", "### 4. Run a navigation script"),
}

# Records the fastest speed the mock robot was told, then prints it.
_PROBE = """
import apyrobo.core.adapters as _adapters
_seen = []
_orig_move = _adapters.MockAdapter.move
def _move(self, x, y, speed=None, *a, **k):
    _seen.append(speed)
    return _orig_move(self, x, y, speed, *a, **k)
_adapters.MockAdapter.move = _move
"""


def _as_mock_run(block: str) -> str:
    code = block.replace("ros2://turtlebot4", "mock://turtlebot4")
    code = code.replace(
        'Agent(provider="llm", model="claude-sonnet-5-5")', 'Agent(provider="rule")'
    )
    # The same block, asked to drive at 9 m/s.
    code = re.sub(r'"(go to|navigate to position) (\([^)]*\))"', r'"\1 \2 at 9 m/s"', code)
    assert "at 9 m/s" in code, "the example's task no longer has coordinates"
    return _PROBE + code + "\nprint('MAX_SPEED', max(s for s in _seen if s is not None))\n"


@pytest.mark.parametrize("name", sorted(BLOCKS))
def test_the_example_wraps_the_robot_in_a_safety_enforcer(name):
    block = BLOCKS[name]
    assert "SafetyEnforcer(robot" in block
    assert "robot=robot" not in block and ", robot)" not in block


@pytest.mark.parametrize("name", sorted(BLOCKS))
def test_the_example_clamps_a_fast_task_on_mock(name):
    run = subprocess.run(
        [sys.executable, "-c", _as_mock_run(BLOCKS[name])],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    speed = float(run.stdout.rsplit("MAX_SPEED", 1)[1].split()[0])
    assert speed <= 0.3, run.stdout


@pytest.mark.parametrize("name", sorted(BLOCKS))
def test_the_example_task_has_coordinates(name):
    # A named place such as "the charging dock" is refused unless someone has defined it.
    assert re.search(r'"(go to|navigate to position) \(\d', BLOCKS[name])
