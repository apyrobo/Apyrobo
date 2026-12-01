"""``apyrobo mcp selftest`` takes ``--max-move-seconds`` like the server does."""

from __future__ import annotations

import shlex

import pytest

from apyrobo import cli

PREFIX = "Next: connect a client with: "


def _run(monkeypatch, capsys, argv):
    monkeypatch.setattr("sys.argv", ["apyrobo", *argv])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    captured = capsys.readouterr()
    return exc.value.code, captured.out, captured.err


def _next_flags(out):
    [line] = [x for x in out.splitlines() if x.startswith(PREFIX)]
    return shlex.split(line[len(PREFIX):])[4:]


def test_flag_after_selftest_is_accepted_and_carried_to_next_line(monkeypatch, capsys):
    code, out, _ = _run(
        monkeypatch, capsys, ["mcp", "selftest", "--max-speed", "0.5", "--max-move-seconds", "5"]
    )
    assert code == 0
    assert _next_flags(out) == ["--max-speed", "0.5", "--max-move-seconds", "5"]
    assert "note  --max-move-seconds 5 is accepted; stopping a long move is not tested" in out


def test_value_after_selftest_wins_over_the_one_before(monkeypatch, capsys):
    code, out, _ = _run(
        monkeypatch, capsys,
        ["mcp", "--max-move-seconds", "30", "selftest", "--max-move-seconds", "5"],
    )
    assert code == 0
    assert _next_flags(out) == ["--max-move-seconds", "5"]


@pytest.mark.parametrize(
    "argv",
    [
        ["mcp", "selftest", "--max-move-seconds", "0"],
        ["mcp", "selftest", "--max-move-seconds", "-1"],
        ["mcp", "selftest", "--max-move-seconds", "nan"],
        ["mcp", "--max-move-seconds", "0", "selftest"],
    ],
)
def test_a_value_the_server_refuses_fails_the_selftest(monkeypatch, capsys, argv):
    code, out, err = _run(monkeypatch, capsys, argv)
    assert code == 1
    assert "--max-move-seconds must be a positive number" in err
    assert "checks passed" not in out
    assert PREFIX not in out


def test_the_server_refuses_the_same_values(monkeypatch, capsys):
    # What the selftest refuses is what apyrobo mcp would exit on at start.
    code, _, err = _run(monkeypatch, capsys, ["mcp", "--max-move-seconds", "0"])
    assert code == 1
    assert "--max-move-seconds must be a positive number" in err


def test_without_the_flag_there_is_no_note(monkeypatch, capsys):
    code, out, _ = _run(monkeypatch, capsys, ["mcp", "selftest"])
    assert code == 0
    assert "--max-move-seconds" not in out


def test_docs_say_selftest_takes_the_flag():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "docs" / "mcp.md").read_text()
    assert "`--max-move-seconds` is checked the same way" in text
