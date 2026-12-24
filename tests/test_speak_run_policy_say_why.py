"""speak and run_policy say what is missing instead of returning a bare False.

With no text (speak) or no policy (run_policy) both handlers used to return
False, so ``apyrobo test-skill speak`` and the executor's failure reason only
said "returned False". They now raise a ValueError naming the missing
parameter, as navigate_to and rotate already do.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

import apyrobo.skills.builtins  # noqa: F401  (registers the handlers)
from apyrobo.core.robot import Robot
from apyrobo.core.schemas import TaskStatus
from apyrobo.skills.executor import SkillExecutor, SkillGraph
from apyrobo.skills.handlers import dispatch
from apyrobo.skills.skill import BUILTIN_SKILLS


class _Voice:
    def __init__(self) -> None:
        self.spoken: list[str] = []

    def speak(self, text: str) -> None:
        self.spoken.append(text)


class _RobotWithVoice:
    def __init__(self) -> None:
        self._voice_adapter = _Voice()


@pytest.mark.parametrize("params", [{}, {"text": None}, {"text": ""}, {"text": "   "}])
def test_speak_without_text_is_refused(params: dict) -> None:
    robot = _RobotWithVoice()
    with pytest.raises(ValueError, match="speak needs something to say: 'text' is missing"):
        dispatch("speak", robot, params)
    assert robot._voice_adapter.spoken == []


def test_speak_with_text_still_speaks() -> None:
    robot = _RobotWithVoice()
    assert dispatch("speak", robot, {"text": "hello"}) is True
    assert robot._voice_adapter.spoken == ["hello"]


def test_speak_without_voice_adapter_still_succeeds() -> None:
    class Bare:
        pass

    assert dispatch("speak", Bare(), {"text": "hello"}) is True


@pytest.mark.parametrize("params", [{}, {"policy": None}])
def test_run_policy_without_policy_is_refused(params: dict) -> None:
    robot = Robot.discover("mock://say_why")
    before = robot.get_position()
    with pytest.raises(ValueError, match="run_policy needs a policy: 'policy' is missing"):
        dispatch("run_policy", robot, params)
    assert robot.get_position() == before


def test_run_policy_with_a_non_policy_still_says_why() -> None:
    robot = Robot.discover("mock://say_why")
    with pytest.raises(TypeError, match="select_action"):
        dispatch("run_policy", robot, {"policy": "not a policy"})


def test_executor_failure_reason_names_the_parameter() -> None:
    # mock:// has no speak capability, so only run_policy gets past the
    # capability check here; speak's reason is covered by dispatch and the CLI.
    robot = Robot.discover("mock://say_why")
    graph = SkillGraph()
    graph.add_skill(BUILTIN_SKILLS["run_policy"])
    result = SkillExecutor(robot).execute_graph(graph)
    assert result.status == TaskStatus.FAILED
    assert "'policy' is missing" in (result.error or "")
    assert "returned False" not in (result.error or "")


@pytest.mark.parametrize("skill_id, reason", [
    ("speak", "speak needs something to say"),
    ("run_policy", "run_policy needs a policy"),
])
def test_test_skill_cli_says_why(tmp_path, skill_id: str, reason: str) -> None:
    """apyrobo test-skill speak / run_policy with no --params names what is missing."""
    env = {"HOME": str(tmp_path), "PATH": "", "PYTHONPATH": ":".join(sys.path)}
    proc = subprocess.run(
        [sys.executable, "-m", "apyrobo.cli", "test-skill", skill_id],
        capture_output=True, text=True, timeout=120, env=env,
    )
    out = proc.stdout + proc.stderr
    assert proc.returncode == 1, out
    assert reason in out
    assert "returned False" not in out


def test_test_skill_cli_speak_with_text_passes(tmp_path) -> None:
    env = {"HOME": str(tmp_path), "PATH": "", "PYTHONPATH": ":".join(sys.path)}
    ok = subprocess.run(
        [sys.executable, "-m", "apyrobo.cli", "test-skill", "speak",
         "--params", json.dumps({"text": "hello"})],
        capture_output=True, text=True, timeout=120, env=env,
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "Passed: 1/1" in ok.stdout
