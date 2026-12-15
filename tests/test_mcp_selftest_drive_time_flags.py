"""``apyrobo mcp selftest`` takes the drive-time zone check flags like the server does."""

from __future__ import annotations

import json
import shlex

import pytest

from apyrobo import cli

PREFIX = "Next: connect a client with: "
CHECK = "--check-zones-during-move"
INTERVAL = "--watchdog-interval"
ZONE = ["--no-go", "2,2,4,4"]
NOTHING_TO_CHECK = "it has nothing to check"


def _run(monkeypatch, capsys, argv):
    monkeypatch.setattr("sys.argv", ["apyrobo", *argv])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    captured = capsys.readouterr()
    return exc.value.code, captured.out, captured.err


def _next_flags(out):
    [line] = [x for x in out.splitlines() if x.startswith(PREFIX)]
    return shlex.split(line[len(PREFIX):])[4:]


def _lines(out, kind, text):
    return [x for x in out.splitlines() if x.startswith(kind) and text in x]


@pytest.mark.parametrize(
    "argv",
    [
        ["mcp", "selftest", *ZONE, CHECK, INTERVAL, "0.5"],
        ["mcp", *ZONE, CHECK, INTERVAL, "0.5", "selftest"],
        ["mcp", INTERVAL, "5", "selftest", *ZONE, CHECK, INTERVAL, "0.5"],
    ],
)
def test_flags_on_either_side_are_noted_and_carried_to_next_line(monkeypatch, capsys, argv):
    code, out, _ = _run(monkeypatch, capsys, argv)
    assert code == 0
    assert _next_flags(out) == [*ZONE, CHECK, INTERVAL, "0.5"]
    [note] = _lines(out, "note", CHECK)
    assert "every 0.5 s" in note
    assert "not tested here" in note
    assert NOTHING_TO_CHECK not in out


def test_the_next_line_is_a_command_that_works(monkeypatch, capsys):
    _, out, _ = _run(monkeypatch, capsys, ["mcp", "selftest", *ZONE, CHECK, INTERVAL, "0.5"])
    monkeypatch.setattr("sys.argv", ["apyrobo", "mcp", "config", "claude-code", *_next_flags(out)])
    try:
        cli.main()
    except SystemExit as exc:
        assert not exc.code
    assert f"{CHECK} {INTERVAL} 0.5" in capsys.readouterr().out


def test_interval_alone_is_accepted_as_the_server_accepts_it(monkeypatch, capsys):
    code, out, _ = _run(monkeypatch, capsys, ["mcp", "selftest", INTERVAL, "0.5"])
    assert code == 0
    assert _next_flags(out) == [INTERVAL, "0.5"]
    [note] = _lines(out, "note", INTERVAL)
    assert "not tested here" in note
    assert CHECK not in out


@pytest.mark.parametrize("value", ["0", "0.1", "11", "-1", "nan"])
@pytest.mark.parametrize("before", [True, False])
def test_an_interval_the_server_refuses_fails_the_selftest(monkeypatch, capsys, value, before):
    flag = [f"{INTERVAL}={value}"]
    argv = ["mcp", *flag, "selftest"] if before else ["mcp", "selftest", *flag]
    code, out, err = _run(monkeypatch, capsys, argv)
    assert code == 1
    assert f"{INTERVAL} must be a number of seconds from 0.2 to 10" in err
    assert "checks passed" not in out
    assert PREFIX not in out


def test_check_without_zone_or_area_warns_that_it_checks_nothing(monkeypatch, capsys):
    code, out, _ = _run(monkeypatch, capsys, ["mcp", "selftest", CHECK])
    assert code == 0  # a warning, not a failure
    assert len(_lines(out, "warn", NOTHING_TO_CHECK)) == 1


def test_an_allowed_area_is_enough_to_check(monkeypatch, capsys):
    code, out, _ = _run(
        monkeypatch, capsys, ["mcp", "selftest", "--allow-area=-5,-5,5,5", CHECK]
    )
    assert code == 0
    assert NOTHING_TO_CHECK not in out


def test_check_turned_on_by_a_policy_file(monkeypatch, capsys, tmp_path):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"check_zones_during_move": True, "watchdog_interval": 0.5}))
    code, out, _ = _run(monkeypatch, capsys, ["mcp", "selftest", "--policy-file", str(path)])
    assert code == 0
    assert len(_lines(out, "warn", NOTHING_TO_CHECK)) == 1
    assert "every 0.5 s" in _lines(out, "note", CHECK)[0]
    # The file carries the setting, so the config line does not repeat it.
    assert CHECK not in _next_flags(out)


def test_without_the_flags_the_report_does_not_mention_them(monkeypatch, capsys):
    code, out, _ = _run(monkeypatch, capsys, ["mcp", "selftest"])
    assert code == 0
    assert "drive-time" not in out
    assert INTERVAL not in out
