"""``apyrobo mcp audit verify PATH``: check an ``--audit-log`` file's hash chain.

Each line ``apyrobo mcp --audit-log`` writes ends with ``prev``, the SHA-256 of
the line before it (the first line of a file: of nothing). A line that was
changed, removed, added or moved breaks the chain at the line after it, and
this prints the first such line. It also lists every ``started`` line that no
later line closes: the server wrote that a move was about to run and never
wrote how it ended (a crash, a kill, a power cut), so the outcome was not
observed. That is all the log can say about it; this never calls it cancelled.
Only a later line for the same tool and arguments closes it, and never one for
a call turned away before it started (``declined``, or ``not_started: true``).

The chain has no key. Anyone who can write the file can rewrite every line and
its hashes, and the last line, or lines cut off the end, leave nothing after
them to break. Copy the file somewhere the robot's machine cannot write to keep
it as evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: ``prev`` on the first line of a file.
FIRST_PREV = hashlib.sha256(b"").hexdigest()


@dataclass
class Report:
    """What :func:`verify` found in one audit log."""

    lines: int = 0
    #: Lines with no ``prev``: written before the chain, so not checked.
    unchained: int = 0
    #: First line (1-based) where the chain breaks, and why; None if intact.
    broken_at: int | None = None
    reason: str = ""
    #: ``started`` lines no later line closes: (line number, entry).
    not_observed: list[tuple[int, dict[str, Any]]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.broken_at is None


def verify(path: str | Path) -> Report:
    """Check the chain of the audit log at *path*; raises ``OSError`` if it
    cannot be read."""
    data = Path(path).read_bytes()
    raw_lines = data.split(b"\n")
    if raw_lines and raw_lines[-1] == b"":
        raw_lines.pop()  # the newline that ends the last line
    report = Report()
    expected = FIRST_PREV
    open_move: tuple[int, dict[str, Any]] | None = None
    chained = False
    for number, raw in enumerate(raw_lines, start=1):
        report.lines = number
        try:
            entry = json.loads(raw)
        except ValueError:
            entry = None
        if not isinstance(entry, dict):
            if report.ok:
                report.broken_at, report.reason = number, "not a JSON object"
            expected = hashlib.sha256(raw).hexdigest()
            continue
        prev = entry.get("prev")
        if prev is None:
            report.unchained += 1
            if chained and report.ok:
                # The server never goes back to unchained lines.
                report.broken_at = number
                report.reason = "it has no prev, but lines before it are chained"
        elif prev != expected and report.ok:
            report.broken_at = number
            report.reason = (
                "its prev does not match the line before it "
                "(a line was changed, removed, added or moved here)"
            )
        else:
            chained = True
        expected = hashlib.sha256(raw).hexdigest()

        # One motion call runs at a time, so the next line for the same tool
        # and arguments that is not "started" says how the open one ended. A
        # call turned away before it started (declined, or marked not_started:
        # refused or cancelled before its started line) closes nothing: after
        # a crash and restart it would hide the move that never closed.
        decision, tool = entry.get("decision"), entry.get("tool")
        if decision == "started":
            if open_move is not None:
                report.not_observed.append(open_move)
            open_move = (number, entry)
        elif (
            open_move is not None
            and decision != "declined"
            and entry.get("not_started") is not True
            and tool == open_move[1].get("tool")
            and entry.get("arguments") == open_move[1].get("arguments")
        ):
            open_move = None
    if open_move is not None:
        report.not_observed.append(open_move)
    return report


def _lines(count: int) -> str:
    return f"{count} line" if count == 1 else f"{count} lines"


def _describe(entry: dict[str, Any]) -> str:
    return f"{entry.get('tool')} at {entry.get('time')}"


def main(args: argparse.Namespace) -> int:
    """Print the report; exit 0 if the chain is intact, 1 if not, 2 if the
    file cannot be read."""
    path = args.audit_path
    try:
        report = verify(path)
    except OSError as exc:
        print(f"Error: cannot read the audit log {path}: {exc.strerror or exc}")
        return 2
    if report.ok:
        chained = report.lines - report.unchained
        print(f"OK  {path}: {_lines(report.lines)}, chain intact ({chained} chained)")
    else:
        print(f"BROKEN  {path}: line {report.broken_at}: {report.reason}")
    if report.unchained:
        verbs = ("has", "it was") if report.unchained == 1 else ("have", "they were")
        print(f"note  {_lines(report.unchained)} {verbs[0]} no prev (written "
              f"before the chain), so {verbs[1]} not checked")
    for number, entry in report.not_observed:
        print(f"not observed  line {number}: {_describe(entry)} started and no "
              "line says how it ended")
    print("note  the chain has no key: whoever can write the file can rewrite it "
          "whole, and lines cut off the end leave no trace; keep a copy elsewhere")
    return 0 if report.ok else 1
