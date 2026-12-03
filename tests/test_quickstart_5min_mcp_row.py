"""The 5-minute quickstart points new users at the MCP server."""

from pathlib import Path

DOC = Path(__file__).resolve().parent.parent / "docs" / "quickstart_5min.md"


def _whats_next_rows() -> list[str]:
    text = DOC.read_text(encoding="utf-8")
    section = text.split("## What's Next", 1)[1].split("\n---", 1)[0]
    return [line for line in section.splitlines() if line.startswith("| ")]


def test_whats_next_has_mcp_row_first() -> None:
    rows = _whats_next_rows()
    # rows[0] is the header; the MCP row comes right after it.
    assert "MCP" in rows[1]
    assert "apyrobo mcp selftest --max-speed 0.5 --no-go 2,2,4,4" in rows[1]
    assert "(mcp.md)" in rows[1]


def test_linked_mcp_guide_exists() -> None:
    assert (DOC.parent / "mcp.md").is_file()


def test_mcp_row_runs_without_the_pypi_release() -> None:
    # ``pip install apyrobo`` gives PyPI 4.0.0, which has no ``apyrobo mcp``,
    # so a bare ``apyrobo mcp selftest`` fails for anyone who took the first
    # install line. The row must give a command that fetches a build with it.
    row = _whats_next_rows()[1]
    assert (
        "`uvx --from git+https://github.com/apyrobo/Apyrobo apyrobo mcp selftest "
        "--max-speed 0.5 --no-go 2,2,4,4`" in row
    )
    assert "4.0.0" in row
