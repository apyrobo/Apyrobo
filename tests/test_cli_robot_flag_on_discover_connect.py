"""discover and connect take --robot URI like execute, plan and mcp do.

They used to take the URI only as a positional, so ``apyrobo connect --robot
mock://a`` failed with "unrecognized arguments: --robot" under the top-level
usage line.
"""

from __future__ import annotations

import sys

import pytest

from apyrobo import cli


def _run(monkeypatch, capsys, *argv: str) -> tuple[int, str, str]:
    monkeypatch.setattr(sys, "argv", ["apyrobo", *argv])
    code = 0
    try:
        cli.main()
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
    out, err = capsys.readouterr()
    return code, out, err


@pytest.mark.parametrize("command", ["discover", "connect"])
def test_robot_flag_works_like_the_positional(monkeypatch, capsys, command):
    code_pos, out_pos, _ = _run(monkeypatch, capsys, command, "mock://flagbot")
    code_flag, out_flag, err = _run(monkeypatch, capsys, command, "--robot", "mock://flagbot")
    assert code_pos == 0
    assert code_flag == 0, err
    assert "unrecognized" not in err
    # connect prints a timing that can differ between runs; compare its first line
    assert out_flag.splitlines()[0] == out_pos.splitlines()[0]
    assert "mock://flagbot" in out_flag or "flagbot" in out_flag


@pytest.mark.parametrize("command", ["discover", "connect"])
def test_no_uri_at_all_still_says_it_is_required(monkeypatch, capsys, command):
    code, _, err = _run(monkeypatch, capsys, command)
    assert code == 2
    assert "required: uri (or --robot URI)" in err


@pytest.mark.parametrize("command", ["discover", "connect"])
def test_two_different_uris_are_refused(monkeypatch, capsys, command):
    code, out, err = _run(monkeypatch, capsys, command, "mock://a", "--robot", "mock://b")
    assert code == 2
    assert "give the robot URI once" in err
    assert "Connecting" not in out


def test_the_same_uri_twice_is_fine(monkeypatch, capsys):
    code, _, err = _run(monkeypatch, capsys, "discover", "mock://a", "--robot", "mock://a")
    assert code == 0, err


def test_a_bad_uri_through_the_flag_gets_the_usual_error(monkeypatch, capsys):
    code, out, err = _run(monkeypatch, capsys, "connect", "--robot", "bogus")
    assert code == 1
    assert "Invalid robot URI" in out + err
