"""voice_loop counts a listen that hears nothing toward max_turns.

Before the fix an empty transcription (silence, Whisper returning "") did not
count as a turn, so ``voice_loop(..., max_turns=N)`` and
``apyrobo voice --listen --max-turns N`` never returned while nothing was
heard. Each call runs in a daemon thread under a timeout so a regression fails
the test instead of hanging the suite.
"""

from __future__ import annotations

import threading
from typing import Any

from apyrobo.core.robot import Robot
from apyrobo.skills.agent import Agent
from apyrobo.voice import MockVoiceAdapter, voice_loop


def _run_with_timeout(fn: Any, timeout_s: float = 1.0) -> tuple[bool, Any]:
    box: dict[str, Any] = {}

    def target() -> None:
        box["value"] = fn()

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout_s)
    return (not t.is_alive()), box.get("value")


class _CountingAdapter(MockVoiceAdapter):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.listens = 0

    def listen(self, timeout_s: float = 5.0) -> str:
        self.listens += 1
        return super().listen(timeout_s)


def test_only_silence_returns_empty_within_a_second() -> None:
    done, turns = _run_with_timeout(
        lambda: voice_loop(
            Agent(provider="rule"),
            Robot.discover("mock://r"),
            MockVoiceAdapter(listen_responses=[""]),
            max_turns=1,
        )
    )
    assert done, "voice_loop did not return: an empty listen did not count"
    assert turns == []


def test_no_responses_at_all_returns_empty() -> None:
    adapter = _CountingAdapter()
    done, turns = _run_with_timeout(
        lambda: voice_loop(
            Agent(provider="rule"), Robot.discover("mock://r"), adapter, max_turns=3
        )
    )
    assert done
    assert turns == []
    assert adapter.listens == 3


def test_empty_listen_uses_up_a_turn_before_a_task() -> None:
    adapter = _CountingAdapter(listen_responses=["", "go to (1, 2)"])
    done, turns = _run_with_timeout(
        lambda: voice_loop(
            Agent(provider="rule"), Robot.discover("mock://r"), adapter, max_turns=2
        ),
        timeout_s=5.0,
    )
    assert done
    assert adapter.listens == 2
    assert [t["input"] for t in turns] == ["go to (1, 2)"]


def test_max_turns_one_with_silence_never_runs_the_next_task() -> None:
    adapter = _CountingAdapter(listen_responses=["", "go to (1, 2)"])
    done, turns = _run_with_timeout(
        lambda: voice_loop(
            Agent(provider="rule"), Robot.discover("mock://r"), adapter, max_turns=1
        )
    )
    assert done
    assert turns == []
    assert adapter.listens == 1
    assert adapter.spoken == []


def test_stop_after_silence_still_says_goodbye() -> None:
    adapter = MockVoiceAdapter(listen_responses=["", "stop"])
    done, turns = _run_with_timeout(
        lambda: voice_loop(
            Agent(provider="rule"), Robot.discover("mock://r"), adapter, max_turns=5
        )
    )
    assert done
    assert turns == []
    assert adapter.spoken == ["Goodbye."]
