"""docs/mcp.md 'When the server itself dies': its links resolve, and its
audit-log sentence holds for a server that is really killed during a move."""

from __future__ import annotations

import json
import re
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_changelog_highlights import _anchors

DOCS = Path(__file__).resolve().parent.parent / "docs"
HEADING = "#### When the server itself dies"

SERVER = """
import sys, time
from apyrobo.mcp_server import build_server
server = build_server(robot_uri="mock://killed", audit_log=sys.argv[1])
def move(x, y, speed=None):
    print("moving", file=sys.__stdout__, flush=True)
    time.sleep(60)
server.toolbox.enforcer._robot.move = move
server.serve(sys.stdin, sys.stdout, watch_client=True)
"""


def _section() -> str:
    text = (DOCS / "mcp.md").read_text(encoding="utf-8")
    start = text.index(HEADING)
    return text[start : text.index("\n### ", start)]


def test_links_into_and_out_of_the_section_resolve() -> None:
    links = re.findall(r"\]\(([^)#]*)#([^)]+)\)", _section())
    assert len(links) == 3
    for page, anchor in links:
        assert anchor in _anchors(DOCS / (page or "mcp.md")), (page, anchor)
    guide = (DOCS / "first-real-robot.md").read_text(encoding="utf-8")
    assert "(mcp.md#when-the-server-itself-dies)" in guide
    assert "when-the-server-itself-dies" in _anchors(DOCS / "mcp.md")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_a_server_killed_during_a_move_leaves_a_started_line_alone(tmp_path: Path) -> None:
    assert "a `started` line with no outcome" in " ".join(_section().split())
    log = tmp_path / "audit.jsonl"
    proc = subprocess.Popen(
        [sys.executable, "-c", SERVER, str(log)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    try:
        for message in (
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                        "clientInfo": {"name": "t", "version": "0"}}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "move_to", "arguments": {"x": 1.0, "y": 0.0}}},
        ):
            proc.stdin.write(json.dumps(message) + "\n")
        proc.stdin.flush()
        assert json.loads(proc.stdout.readline())["id"] == 1
        assert proc.stdout.readline() == "moving\n"
        proc.send_signal(signal.SIGKILL)
        assert proc.wait(15) == -signal.SIGKILL
    finally:
        proc.kill()
        proc.wait()
        proc.stdin.close()
        proc.stdout.close()
    assert [json.loads(line)["decision"] for line in log.read_text().splitlines()] == ["started"]
    done = subprocess.run(
        [sys.executable, "-m", "apyrobo", "mcp", "audit", "verify", str(log)],
        capture_output=True, text=True, timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert "not observed  line 1" in done.stdout
