"""A mistyped option is named in the error, not blamed on its value.

On commands with sub-commands (``apyrobo mcp``, ``apyrobo`` itself) argparse
used to read the value of an unknown option as the sub-command, so
``apyrobo mcp --max-sped 0.3`` failed with "invalid choice: '0.3' (choose
from 'config', ...)", which points at the wrong word.
"""

from __future__ import annotations

import re
import sys

import pytest

from apyrobo import cli


def _run(monkeypatch, capsys, argv: list[str]) -> tuple[int, str]:
    monkeypatch.setattr(sys, "argv", ["apyrobo", *argv])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    return exc.value.code, capsys.readouterr().err


@pytest.mark.parametrize(
    "argv,expected",
    [
        (["mcp", "--max-sped", "0.3"],
         "unrecognized argument: --max-sped (did you mean --max-speed?)"),
        (["mcp", "--allowed-area", "0,0,1,1"],
         "unrecognized argument: --allowed-area (did you mean --allow-area?)"),
        (["mcp", "--max-sped=0.3"], "unrecognized arguments: --max-sped=0.3"),
        (["mcp", "--zzz-unknown", "1"], "unrecognized argument: --zzz-unknown\n"),
    ],
)
def test_mistyped_option_is_named(monkeypatch, capsys, argv, expected):
    code, err = _run(monkeypatch, capsys, argv)
    assert code == 2
    assert expected in err
    assert "invalid choice" not in err


def test_unknown_sub_command_still_lists_the_choices(monkeypatch, capsys):
    code, err = _run(monkeypatch, capsys, ["mcp", "nope"])
    assert code == 2
    assert "invalid choice: 'nope'" in err
    # Python 3.12.8+ and 3.13.1+ print the choices without quotes.
    assert re.search(r"choose from .*\bselftest\b", err)


def test_top_level_mistyped_option_is_named(monkeypatch, capsys):
    code, err = _run(monkeypatch, capsys, ["--zzz-unknown", "1"])
    assert code == 2
    assert "unrecognized argument: --zzz-unknown" in err
