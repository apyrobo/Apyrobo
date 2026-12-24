"""An option a command does not take is reported by that command.

``apyrobo execute "go to (3, 3)" --robot mock://tb --simulate`` used to print
the top-level usage, with every sub-command, and "apyrobo: error: unrecognized
arguments: --simulate", which said nothing about which command refused it or
that ``--simulate`` belongs to ``apyrobo plan``.
"""

from __future__ import annotations

import sys

import pytest

from apyrobo import cli


def _run(monkeypatch, capsys, argv: list[str]) -> tuple[int, str]:
    monkeypatch.setattr(sys, "argv", ["apyrobo", *argv])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    return exc.value.code, capsys.readouterr().err


def test_option_of_another_command_names_that_command(monkeypatch, capsys):
    code, err = _run(monkeypatch, capsys,
                     ["execute", "go to (3, 3)", "--robot", "mock://tb", "--simulate"])
    assert code == 2
    assert ("apyrobo execute: error: unrecognized arguments: --simulate "
            "(--simulate is an option of apyrobo plan)") in err
    assert "usage: apyrobo execute" in err
    assert "{discover,plan" not in err


def test_mistyped_option_suggests_the_close_one(monkeypatch, capsys):
    code, err = _run(monkeypatch, capsys,
                     ["execute", "go to (3, 3)", "--robot", "mock://tb", "--provder", "rule"])
    assert code == 2
    assert ("apyrobo execute: error: unrecognized arguments: --provder rule "
            "(did you mean --provider?)") in err


def test_nested_sub_command_reports_itself(monkeypatch, capsys):
    code, err = _run(monkeypatch, capsys, ["mcp", "selftest", "--robto", "mock://x"])
    assert code == 2
    assert ("apyrobo mcp selftest: error: unrecognized arguments: --robto mock://x "
            "(did you mean --robot?)") in err


def test_equals_form_keeps_argparse_text_and_adds_hint(monkeypatch, capsys):
    code, err = _run(monkeypatch, capsys, ["mcp", "--max-sped=0.3"])
    assert code == 2
    assert ("apyrobo mcp: error: unrecognized arguments: --max-sped=0.3 "
            "(did you mean --max-speed?)") in err


def test_unknown_option_with_no_match_gets_no_hint(monkeypatch, capsys):
    code, err = _run(monkeypatch, capsys,
                     ["plan", "go to (3, 3)", "--robot", "mock://tb", "--zzz-unknown"])
    assert code == 2
    assert err.rstrip().endswith("apyrobo plan: error: unrecognized arguments: --zzz-unknown")


def test_extra_positional_is_reported_by_its_command(monkeypatch, capsys):
    code, err = _run(monkeypatch, capsys, ["connect", "mock://a", "extra"])
    assert code == 2
    assert "apyrobo connect: error: unrecognized arguments: extra" in err


def test_valid_command_still_runs(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv",
                        ["apyrobo", "execute", "go to (3, 3)", "--robot", "mock://tb"])
    try:
        cli.main()
    except SystemExit as exc:
        assert exc.code in (0, None)
    assert "unrecognized" not in capsys.readouterr().err
