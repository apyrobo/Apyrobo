"""apyrobo mcp audit verify counts lines in plain English: '1 line', not
'1 lines', in the OK line and in the note about lines written before the
chain."""
from __future__ import annotations

import argparse

import pytest

from apyrobo.mcp_audit import main
from apyrobo.mcp_server import AuditLog


@pytest.fixture
def log(tmp_path):
    return tmp_path / "audit.jsonl"


def run(log, capsys):
    code = main(argparse.Namespace(audit_path=str(log)))
    return code, capsys.readouterr().out


def test_one_chained_line_says_one_line(log, capsys):
    AuditLog(log).record({"time": "t0", "tool": "stop", "decision": "ran"})
    code, out = run(log, capsys)
    assert code == 0
    assert ": 1 line, chain intact (1 chained)" in out
    assert "1 lines" not in out


def test_two_chained_lines_say_two_lines(log, capsys):
    audit = AuditLog(log)
    audit.record({"time": "t0", "tool": "stop", "decision": "ran"})
    audit.record({"time": "t1", "tool": "stop", "decision": "ran"})
    code, out = run(log, capsys)
    assert code == 0
    assert ": 2 lines, chain intact (2 chained)" in out


def test_one_old_line_without_prev_is_singular(log, capsys):
    log.write_bytes(b'{"tool":"stop","decision":"ran"}\n')
    AuditLog(log).record({"time": "t1", "tool": "stop", "decision": "ran"})
    code, out = run(log, capsys)
    assert code == 0
    assert ": 2 lines, chain intact (1 chained)" in out
    assert "note  1 line has no prev (written before the chain), so it was not checked" in out


def test_two_old_lines_without_prev_are_plural(log, capsys):
    log.write_bytes(
        b'{"tool":"stop","decision":"ran"}\n{"tool":"stop","decision":"ran"}\n'
    )
    code, out = run(log, capsys)
    assert code == 0
    assert "note  2 lines have no prev (written before the chain), so they were not checked" in out


def test_an_empty_log_says_zero_lines(log, capsys):
    log.write_bytes(b"")
    code, out = run(log, capsys)
    assert code == 0
    assert ": 0 lines, chain intact (0 chained)" in out
