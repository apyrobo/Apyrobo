"""docs/mcp.md links examples/07_injected_instruction.py, so readers find the
prompt-injection demo, and the refusal code it names is one the example's
test asserts. The quoted output itself is checked against a real run in
tests/test_example_injected_instruction.py."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "mcp.md"
EXAMPLE = "examples/07_injected_instruction.py"


def _section() -> str:
    doc = DOC.read_text(encoding="utf-8")
    assert "### What an injected instruction gets" in doc
    return doc.split("### What an injected instruction gets", 1)[1].split("\n### ", 1)[0]


def test_docs_mcp_links_the_injected_instruction_example():
    section = _section()
    assert f"(../{EXAMPLE})" in section
    assert (ROOT / EXAMPLE).is_file()
    assert f"python {EXAMPLE}" in section


def test_quoted_refusal_code_is_one_the_example_test_asserts():
    section = _section()
    example_test = (ROOT / "tests" / "test_example_injected_instruction.py").read_text(
        encoding="utf-8"
    )
    assert "refused [collision_zone]" in section
    assert "refused [collision_zone]" in example_test
    assert "`collision_zone`" in section
