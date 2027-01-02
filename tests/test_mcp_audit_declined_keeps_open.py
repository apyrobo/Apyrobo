"""apyrobo mcp audit verify: a call turned away before it started closes no move.

After a crash and a restart on the same --audit-log, the next line for the same
tool used to close the move the crash left open, even a declined or refused
call that never ran, so the lost move was no longer listed as not observed.
"""
from __future__ import annotations

import json
import sys

from apyrobo.mcp_audit import verify
from apyrobo.mcp_server import AuditLog
from tests.mcp_stdio import talk

CRASHED = {"x": 2, "y": 0}
LATER = {"x": 9, "y": 9}


def write(log, *lines):
    audit = AuditLog(log)
    for decision, arguments, extra in lines:
        audit.record({"tool": "move_to", "arguments": arguments, "decision": decision, **extra})


def open_lines(log):
    return [number for number, _ in verify(log).not_observed]


def test_a_declined_move_after_a_restart_keeps_the_crashed_move_open(tmp_path):
    log = tmp_path / "audit.jsonl"
    write(log, ("started", CRASHED, {}))
    write(log, ("declined", LATER, {}))  # a new server process, same file
    assert open_lines(log) == [1]


def test_a_declined_retry_of_the_same_move_keeps_it_open(tmp_path):
    log = tmp_path / "audit.jsonl"
    write(log, ("started", CRASHED, {}))
    write(log, ("declined", CRASHED, {}))
    assert open_lines(log) == [1]


def test_a_refusal_before_the_start_keeps_the_crashed_move_open(tmp_path):
    log = tmp_path / "audit.jsonl"
    write(log, ("started", CRASHED, {}))
    write(log, ("refused", CRASHED, {"not_started": True}))
    write(log, ("cancelled", CRASHED, {"not_started": True}))
    assert open_lines(log) == [1]


def test_an_outcome_for_other_arguments_does_not_close_the_move(tmp_path):
    log = tmp_path / "audit.jsonl"
    write(log, ("started", CRASHED, {}), ("ran", LATER, {}))
    assert open_lines(log) == [1]


def test_a_refusal_after_the_start_still_closes_the_move(tmp_path):
    log = tmp_path / "audit.jsonl"
    write(log, ("started", CRASHED, {}), ("refused", CRASHED, {}))
    assert open_lines(log) == []


def test_the_crashed_move_and_the_one_after_it_are_told_apart(tmp_path):
    log = tmp_path / "audit.jsonl"
    write(log, ("started", CRASHED, {}))
    write(log, ("declined", LATER, {}), ("started", LATER, {}), ("clamped", LATER, {}))
    assert open_lines(log) == [1]


def test_the_server_marks_a_move_it_turns_away_before_it_starts(tmp_path):
    log = tmp_path / "audit.jsonl"
    cmd = [sys.executable, "-m", "apyrobo.cli", "mcp", "--audit-log", str(log), "--confirm-moves"]
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                    "clientInfo": {"name": "t", "version": "0"}}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
         "params": {"name": "move_to", "arguments": LATER}},
    ]
    talk(cmd, "\n".join(json.dumps(m) for m in messages) + "\n", last_id=2)
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    # The client never asked for elicitation, so the move cannot be confirmed.
    assert lines[0]["tool"] == "move_to" and lines[0]["decision"] == "refused"
    assert lines[0]["not_started"] is True
