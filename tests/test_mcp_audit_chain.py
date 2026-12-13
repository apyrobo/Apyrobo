"""apyrobo mcp --audit-log hash chain, and apyrobo mcp audit verify."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import pytest

from apyrobo.mcp_audit import FIRST_PREV, verify
from apyrobo.mcp_server import AuditLog
from tests.mcp_stdio import talk


@pytest.fixture
def log(tmp_path):
    return tmp_path / "audit.jsonl"


def write(log, *decisions, tool="move_to"):
    audit = AuditLog(log)
    for i, decision in enumerate(decisions):
        audit.record({"time": f"t{i}", "tool": tool, "decision": decision})


def raw_lines(log):
    return log.read_bytes().splitlines()


def set_lines(log, lines):
    log.write_bytes(b"".join(line + b"\n" for line in lines))


def run_verify(log):
    return subprocess.run(
        [sys.executable, "-m", "apyrobo.cli", "mcp", "audit", "verify", str(log)],
        capture_output=True, text=True, timeout=60,
    )


def test_each_line_chains_to_the_one_before(log):
    write(log, "started", "ran", "started", "clamped")
    lines = raw_lines(log)
    assert json.loads(lines[0])["prev"] == FIRST_PREV
    for before, line in zip(lines, lines[1:], strict=False):
        assert json.loads(line)["prev"] == hashlib.sha256(before).hexdigest()


def test_a_clean_log_verifies(log):
    write(log, "started", "ran", "started", "clamped")
    report = verify(log)
    assert report.ok and report.lines == 4 and report.not_observed == []
    done = run_verify(log)
    assert done.returncode == 0, done.stdout
    assert done.stdout.startswith("OK ")


def test_an_edited_line_breaks_the_chain_at_the_next_line(log):
    write(log, "started", "refused", "started", "ran")
    lines = raw_lines(log)
    lines[1] = lines[1].replace(b'"refused"', b'"ran"')
    set_lines(log, lines)
    report = verify(log)
    assert report.broken_at == 3
    done = run_verify(log)
    assert done.returncode == 1
    assert "BROKEN" in done.stdout and "line 3" in done.stdout


def test_a_deleted_line_breaks_the_chain_where_it_was(log):
    write(log, "started", "ran", "started", "ran")
    lines = raw_lines(log)
    del lines[1]
    set_lines(log, lines)
    assert verify(log).broken_at == 2


def test_swapped_lines_break_the_chain_at_the_first_of_them(log):
    write(log, "started", "ran", "started", "ran")
    lines = raw_lines(log)
    lines[1], lines[2] = lines[2], lines[1]
    set_lines(log, lines)
    assert verify(log).broken_at == 2


def test_a_line_that_is_not_json_breaks_the_chain(log):
    write(log, "started", "ran")
    set_lines(log, [raw_lines(log)[0], b"garbage", raw_lines(log)[1]])
    assert verify(log).broken_at == 2


def test_dropping_prev_after_the_chain_started_is_caught(log):
    write(log, "started", "ran", "started")
    lines = raw_lines(log)
    entry = json.loads(lines[1])
    del entry["prev"]
    lines[1] = json.dumps(entry, separators=(",", ":")).encode()
    set_lines(log, lines)
    assert verify(log).broken_at == 2


def test_a_crash_mid_move_shows_as_not_observed_never_cancelled(log):
    write(log, "started", "ran", "started")  # the server died during the move
    report = verify(log)
    assert report.ok
    assert [number for number, _ in report.not_observed] == [3]
    done = run_verify(log)
    assert done.returncode == 0
    assert "not observed  line 3" in done.stdout
    assert "cancel" not in done.stdout


def test_a_restart_after_a_crash_keeps_the_lost_move_not_observed(log):
    write(log, "started")
    write(log, "started", "ran")  # a new server process, same file
    report = verify(log)
    assert report.ok
    assert [number for number, _ in report.not_observed] == [1]


def test_a_stop_during_a_move_does_not_close_the_move(log):
    audit = AuditLog(log)
    audit.record({"tool": "move_to", "decision": "started"})
    audit.record({"tool": "stop", "decision": "ran"})
    audit.record({"tool": "move_to", "decision": "stopped"})
    assert verify(log).not_observed == []


def test_old_lines_without_prev_verify_as_unchained(log):
    old = [b'{"tool":"move_to","decision":"started"}', b'{"tool":"move_to","decision":"ran"}']
    set_lines(log, old)
    write(log, "started", "ran")  # the upgraded server chains onto them
    report = verify(log)
    assert report.ok and report.unchained == 2 and report.lines == 4
    assert json.loads(raw_lines(log)[2])["prev"] == hashlib.sha256(old[1]).hexdigest()
    assert "2 lines have no prev" in run_verify(log).stdout


def test_a_rotated_file_starts_a_new_chain(log, tmp_path):
    write(log, "started", "ran")
    log.rename(tmp_path / "audit.jsonl.1")
    write(log, "started", "ran")
    assert json.loads(raw_lines(log)[0])["prev"] == FIRST_PREV
    assert verify(log).ok and verify(tmp_path / "audit.jsonl.1").ok


def test_a_line_cut_short_by_a_crash_stays_its_own_line(log):
    write(log, "started")
    with open(log, "ab") as f:
        f.write(b'{"tool":"move_to","deci')  # torn write, no newline
    write(log, "ran")
    lines = raw_lines(log)
    assert len(lines) == 3
    assert json.loads(lines[2])["prev"] == hashlib.sha256(b'{"tool":"move_to","deci').hexdigest()
    assert verify(log).broken_at == 2


def test_a_missing_file_exits_2(tmp_path):
    done = run_verify(tmp_path / "nope.jsonl")
    assert done.returncode == 2
    assert "Traceback" not in done.stderr


def test_a_real_server_log_verifies(log):
    cmd = [sys.executable, "-m", "apyrobo.cli", "mcp"]
    cmd += ["--audit-log", str(log), "--max-speed", "0.5"]
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                    "clientInfo": {"name": "t", "version": "0"}}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
         "params": {"name": "move_to", "arguments": {"x": 1.0, "y": 0.0, "speed": 9}}},
    ]
    talk(cmd, "\n".join(json.dumps(m) for m in messages) + "\n", last_id=2)
    report = verify(log)
    assert report.ok and report.lines == 3 and report.not_observed == []


def test_the_docs_example_lines_verify(tmp_path):
    from pathlib import Path

    doc = (Path(__file__).resolve().parents[1] / "docs" / "mcp.md").read_text()
    section = doc.split("### Keep an audit log", 1)[1]
    example = section.split("```json\n", 1)[1].split("```", 1)[0]
    log = tmp_path / "example.jsonl"
    log.write_text(example)
    report = verify(log)
    assert report.ok and report.lines == 2 and report.unchained == 0
    assert "no signature" not in section.split("## On a ROS 2 robot", 1)[0]
