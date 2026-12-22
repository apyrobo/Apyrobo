"""apyrobo tutorial only says 'Tutorial complete!' when every step ran."""

from __future__ import annotations

import argparse
import builtins
import io

import pytest

from apyrobo.cli import _TUTORIAL_STEPS, cmd_tutorial


def _run(monkeypatch, capsys, answers) -> str:
    """Run the interactive tutorial, answering each prompt from *answers*.

    An answer that is an exception class is raised from input() instead.
    """
    it = iter(answers)

    def fake_input(prompt: str = "") -> str:
        print(prompt)
        answer = next(it)
        if isinstance(answer, type) and issubclass(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr(builtins, "input", fake_input)
    cmd_tutorial(argparse.Namespace(non_interactive=False))
    return capsys.readouterr().out


def test_pressing_enter_through_every_step_completes(monkeypatch, capsys) -> None:
    out = _run(monkeypatch, capsys, [""] * (len(_TUTORIAL_STEPS) - 1))
    assert "Tutorial complete!" in out
    assert "wave 3/3" in out


@pytest.mark.parametrize("answer", ["q", "quit", "exit"])
def test_quitting_does_not_claim_completion(monkeypatch, capsys, answer) -> None:
    out = _run(monkeypatch, capsys, [answer])
    assert "Exiting tutorial." in out
    assert "Tutorial complete!" not in out
    assert "Explore further" not in out


def test_ctrl_c_does_not_claim_completion(monkeypatch, capsys) -> None:
    out = _run(monkeypatch, capsys, ["", KeyboardInterrupt])
    assert "Exiting tutorial." in out
    assert "Tutorial complete!" not in out


def test_closed_stdin_says_where_it_stopped_and_how_to_see_all(monkeypatch, capsys) -> None:
    out = _run(monkeypatch, capsys, [EOFError])
    total = len(_TUTORIAL_STEPS)
    assert f"stopped at step 1 of {total}" in out
    assert "apyrobo tutorial --non-interactive" in out
    assert "Tutorial complete!" not in out


def test_real_closed_stdin(monkeypatch, capsys) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    cmd_tutorial(argparse.Namespace(non_interactive=False))
    out = capsys.readouterr().out
    assert "--non-interactive" in out
    assert "Tutorial complete!" not in out


def test_non_interactive_still_completes(capsys) -> None:
    cmd_tutorial(argparse.Namespace(non_interactive=True))
    out = capsys.readouterr().out
    assert "Tutorial complete!" in out
    assert "Exiting tutorial." not in out
