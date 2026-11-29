"""After a passing ``apyrobo mcp selftest``, say which config command comes next."""

from __future__ import annotations

import shlex

import pytest

from apyrobo import cli, mcp_selftest

PREFIX = "Next: connect a client with: "


def _selftest(monkeypatch, capsys, argv):
    monkeypatch.setattr("sys.argv", ["apyrobo", *argv])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    return exc.value.code, capsys.readouterr().out


def _next_lines(out):
    return [line[len(PREFIX):] for line in out.splitlines() if line.startswith(PREFIX)]


@pytest.mark.parametrize(
    ("argv", "flags"),
    [
        (["mcp", "selftest"], []),
        (
            ["mcp", "selftest", "--max-speed", "0.5", "--no-go", "2,2,4,4"],
            ["--max-speed", "0.5", "--no-go", "2,2,4,4"],
        ),
        (
            ["mcp", "--max-move-seconds", "30", "selftest", "--confirm-moves",
             "--allow-area", "-5,-5,5,5"],
            ["--allow-area", "-5,-5,5,5", "--confirm-moves", "--max-move-seconds", "30"],
        ),
    ],
)
def test_a_pass_prints_a_config_command_that_runs_with_the_same_flags(
    monkeypatch, capsys, argv, flags
):
    code, out = _selftest(monkeypatch, capsys, argv)
    assert code == 0
    [command] = _next_lines(out)
    words = shlex.split(command)
    assert words[:4] == ["apyrobo", "mcp", "config", mcp_selftest.NEXT_CLIENT]
    assert words[4:] == flags
    assert "apyrobo mcp config --help" in out
    assert out.rstrip().splitlines()[-2].startswith(PREFIX)

    code, config = _selftest(monkeypatch, capsys, words[1:])
    assert code in (0, None)
    for flag in flags:
        assert flag in config


def test_policy_file_and_audit_log_are_carried_as_absolute_paths(
    monkeypatch, capsys, tmp_path
):
    policy = tmp_path / "policy.yaml"
    policy.write_text("name: dock\nmax_speed: 0.4\n")
    log = tmp_path / "audit.jsonl"
    monkeypatch.chdir(tmp_path)
    code, out = _selftest(
        monkeypatch, capsys,
        ["mcp", "selftest", "--policy-file", "policy.yaml", "--audit-log", "audit.jsonl"],
    )
    assert code == 0
    [command] = _next_lines(out)
    words = shlex.split(command)
    assert words[words.index("--policy-file") + 1] == str(policy.resolve())
    assert words[words.index("--audit-log") + 1] == str(log.resolve())

    code, _ = _selftest(monkeypatch, capsys, words[1:])
    assert code in (0, None)


def test_a_failing_selftest_prints_no_next_line(monkeypatch, capsys):
    failing = [mcp_selftest.Check(False, "normal move", "broken")]
    monkeypatch.setattr(mcp_selftest, "run_checks", lambda server: failing)
    code, out = _selftest(monkeypatch, capsys, ["mcp", "selftest", "--max-speed", "0.5"])
    assert code == 1
    assert "FAIL  normal move" in out
    assert _next_lines(out) == []
    assert "Next:" not in out


def test_flags_the_config_would_refuse_print_no_next_line():
    assert mcp_selftest.next_command(max_move_seconds=0.0) is None
    assert mcp_selftest.next_command(max_speed=0.5) == (
        f"apyrobo mcp config {mcp_selftest.NEXT_CLIENT} --max-speed 0.5"
    )
