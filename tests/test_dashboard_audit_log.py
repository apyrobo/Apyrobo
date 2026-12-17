"""`apyrobo dashboard --audit-log PATH` shows what a running apyrobo mcp logged.

The file belongs to the server: the page only reads it, and says so when there
is nothing to read instead of looking as if all were well.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

from apyrobo import dashboard
from apyrobo.cli import main
from apyrobo.core.robot import Robot
from apyrobo.dashboard import RobotDashboard, _render_audit_partial, read_audit_tail
from apyrobo.mcp_server import AuditLog, build_server


def line(decision="ran", **more):
    entry = {"time": "2026-11-04T10:15:02.114+00:00", "tool": "move_to", "decision": decision}
    return json.dumps({**entry, **more}).encode() + b"\n"


def panels(audit_log):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    dash = RobotDashboard(Robot.discover("mock://turtlebot4"), audit_log=audit_log)
    client = TestClient(dash.create_fastapi_app())
    return dash, lambda name: client.get(f"/partials/{name}").text


def call(server, tool, arguments):
    return server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": tool, "arguments": arguments},
    })


def test_the_page_shows_what_a_real_server_wrote(tmp_path):
    path = tmp_path / "audit.jsonl"
    zone = {"x_min": 2, "y_min": 2, "x_max": 4, "y_max": 4}
    server = build_server("mock://turtlebot4", no_go_zones=[zone], audit_log=path)
    call(server, "move_to", {"x": 1.0, "y": 0.0})
    call(server, "move_to", {"x": 3.0, "y": 3.0})
    before = path.read_bytes()

    page = _render_audit_partial(path)

    assert path.read_bytes() == before
    decisions = [json.loads(raw)["decision"] for raw in before.splitlines()]
    assert decisions[0] == "started" and decisions[-1] == "refused"
    assert [e["decision"] for e in read_audit_tail(path)[0]] == decisions[::-1]
    assert page.index(">refused<") < page.index(">ran<") < page.rindex(">started<")
    assert "REFUSED" in page


def test_the_flag_changes_both_panels(tmp_path):
    path = tmp_path / "audit.jsonl"
    path.write_bytes(line())
    _, get = panels(path)
    assert get("safety") == _render_audit_partial(path)
    assert "under Safety Events" in get("history")


def test_without_the_flag_the_page_is_as_before():
    _, get = panels(None)
    assert get("safety") == dashboard._render_safety_partial([])
    assert get("history") == dashboard._render_history_partial([])


def test_events_recorded_in_this_process_still_show(tmp_path):
    path = tmp_path / "audit.jsonl"
    path.write_bytes(line())
    dash, get = panels(path)
    dash.record_safety_event("collision_zone", "seen here")
    assert "seen here" in get("safety") and ">ran<" in get("safety")


def test_missing_and_empty_files_say_so(tmp_path):
    path = tmp_path / "audit.jsonl"
    assert "does not exist" in _render_audit_partial(path)
    assert str(path) in _render_audit_partial(path)
    assert not path.exists()  # looking must not create it
    AuditLog(path)  # what the server does at start
    assert "No motion decisions" in _render_audit_partial(path)


def test_a_half_written_last_line_is_skipped_until_it_is_whole(tmp_path):
    path = tmp_path / "audit.jsonl"
    path.write_bytes(line("ran") + line("refused")[:-1])
    entries, unreadable = read_audit_tail(path)
    assert [e["decision"] for e in entries] == ["ran"] and unreadable == 0
    with open(path, "ab") as log:
        log.write(b"\n")
    assert [e["decision"] for e in read_audit_tail(path)[0]] == ["refused", "ran"]


def test_lines_that_are_not_decisions_are_counted_not_hidden(tmp_path):
    path = tmp_path / "audit.jsonl"
    path.write_bytes(b'{"time":"2026\n[1]\n\xff\xfe\n' + b"[" * 100_000 + b"\n\n" + line())
    entries, unreadable = read_audit_tail(path)
    assert len(entries) == 1 and unreadable == 4
    assert "4 line(s) that are not a decision" in _render_audit_partial(path)


def test_only_the_tail_of_a_long_log_is_read(tmp_path, monkeypatch):
    path = tmp_path / "audit.jsonl"
    lines = [line(detail=f"move {i:04d}") for i in range(500)]
    path.write_bytes(b"".join(lines))
    newest = [f"move {i:04d}" for i in range(499, 479, -1)]
    assert [e["detail"] for e in read_audit_tail(path)[0]] == newest
    # A tail that starts exactly at a line keeps it; one byte less drops it.
    for size, shown in ((3 * len(lines[0]), 3), (3 * len(lines[0]) - 1, 2)):
        monkeypatch.setattr(dashboard, "_AUDIT_TAIL_BYTES", size)
        entries, unreadable = read_audit_tail(path)
        assert [e["detail"] for e in entries] == newest[:shown] and unreadable == 0


def test_every_value_from_the_file_is_escaped(tmp_path):
    bad = "<script>x</script>"
    path = tmp_path / "audit.jsonl"
    plain = line(bad, tool=bad, time=bad, detail=bad)
    path.write_bytes(plain + line(None, tool=[bad], detail={bad: 1}))
    page = _render_audit_partial(path)
    assert "<script" not in page and page.count("&lt;script&gt;") == 6


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_a_pipe_is_refused_without_reading_from_it(tmp_path):
    path = tmp_path / "pipe"
    os.mkfifo(path)
    assert "not a regular file" in _render_audit_partial(path)


def test_the_flag_reaches_the_page_and_the_open_host_warning(tmp_path, monkeypatch, capsys):
    pytest.importorskip("fastapi")
    uvicorn = pytest.importorskip("uvicorn")
    from apyrobo import dashboard as module

    seen = {}

    class Spy(RobotDashboard):
        def __init__(self, *args, **kwargs):
            seen.update(kwargs)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(module, "RobotDashboard", Spy)
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    path = str(tmp_path / "audit.jsonl")
    argv = ["apyrobo", "dashboard", "--host", "0.0.0.0", "--audit-log", path]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    assert seen["audit_log"] == path
    out = capsys.readouterr()
    assert "safety events and audit log" in out.out + out.err
