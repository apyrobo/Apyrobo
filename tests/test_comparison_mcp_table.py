"""The "Which robot MCP server fits you" table in docs/comparison.md.

Each row other than APYROBO's says it was read from the project's own
README or code at a named commit, so every such row must link the
project's repository and name that commit.
"""

from __future__ import annotations

import re
from pathlib import Path

DOC = Path(__file__).resolve().parents[1] / "docs" / "comparison.md"

ROW_LINK = re.compile(r"^\| \[[^\]]+\]\((https://github\.com/[\w.-]+/[\w.-]+)\)")
COMMIT = re.compile(r"\(([0-9a-f]{7})[;)]")


def _table_rows() -> list[str]:
    text = DOC.read_text(encoding="utf-8")
    section = text.split("## Which robot MCP server fits you", 1)[1]
    section = section.split("\n---", 1)[0]
    lines = [line for line in section.splitlines() if line.startswith("| ")]
    # Header row, then the separator ("|---|") is not "| "-prefixed.
    return lines[1:]


def test_table_has_apyrobo_and_other_projects() -> None:
    rows = _table_rows()
    assert rows[0].startswith("| APYROBO")
    assert len(rows) >= 2


def test_every_other_row_links_a_repo_and_names_a_commit() -> None:
    for row in _table_rows()[1:]:
        first_cell = row.split(" | ", 1)[0]
        assert ROW_LINK.match(row), f"no repository link: {first_cell}"
        assert COMMIT.search(first_cell), f"no commit named: {first_cell}"


def test_wisevision_row_uses_the_current_repository_name() -> None:
    rows = [r for r in _table_rows() if "WiseVision" in r.split(" | ", 1)[0]]
    assert len(rows) == 1
    assert "https://github.com/wise-vision/ros2_mcp)" in rows[0]
    assert "ROS2_MCP_READONLY=1" in rows[0]


def test_rde_mcp_ros_2_row_links_repo_and_pypi() -> None:
    rows = [r for r in _table_rows() if "rde-mcp-ros-2" in r.split(" | ", 1)[0]]
    assert len(rows) == 1
    assert "https://github.com/ranch-hand-robotics/rde-mcp-ros-2)" in rows[0]
    assert "https://pypi.org/project/rde-mcp-ros-2/)" in rows[0]
    assert rows[0].rstrip().endswith("| MIT |")


RAW_CALLS = "Raw topic, service or action calls"


def _raw_calls_cells() -> list[tuple[str, str]]:
    text = DOC.read_text(encoding="utf-8")
    section = text.split("## Which robot MCP server fits you", 1)[1]
    section = section.split("\n---", 1)[0]
    lines = [line for line in section.splitlines() if line.startswith("| ")]
    header = [c.strip() for c in lines[0].strip("|").split(" | ")]
    col = header.index(RAW_CALLS)
    cells = []
    for row in lines[1:]:
        parts = [c.strip() for c in row.strip().strip("|").split(" | ")]
        assert len(parts) == len(header), f"wrong column count: {parts[0]}"
        cells.append((parts[0], parts[col]))
    return cells


def test_every_row_says_whether_it_exposes_raw_calls() -> None:
    cells = _raw_calls_cells()
    assert len(cells) >= 2
    for project, cell in cells:
        assert cell.startswith(("Yes", "No", "not checked")), (
            f"{project}: raw-calls cell must start Yes, No or 'not checked'"
        )


def test_apyrobo_raw_calls_cell_is_no_and_links_the_tool_list() -> None:
    project, cell = _raw_calls_cells()[0]
    assert project.startswith("APYROBO")
    assert cell.startswith("No")
    assert "(mcp.md#tools)" in cell


def test_raw_calls_yes_cells_name_the_tools_and_the_file_read() -> None:
    for project, cell in _raw_calls_cells()[1:]:
        if cell.startswith(("Yes", "No")):
            assert "`" in cell and "(`" in cell, (
                f"{project}: name the tools and the file they were read from"
            )


def test_raw_calls_note_under_the_table() -> None:
    text = DOC.read_text(encoding="utf-8")
    assert "check\nwhether yours has an allowlist" in text


MCP_DOC = DOC.parent / "mcp.md"
REPO_LINK = re.compile(r"\]\((https://github\.com/[\w.-]+/[\w.-]+)\)")


def _mcp_md_server_repos() -> list[str]:
    """Repository links in docs/mcp.md's 'How APYROBO fits' server table."""
    text = MCP_DOC.read_text(encoding="utf-8")
    section = text.split("## How APYROBO fits with other robot MCP servers", 1)[1]
    section = section.split("\n## ", 1)[0]
    repos = []
    for line in section.splitlines():
        if not line.startswith("| ["):
            continue
        first_cell = line.split(" | ", 1)[0]
        match = REPO_LINK.search(first_cell)
        assert match, f"server row without a repository link: {first_cell}"
        repos.append(match.group(1))
    return repos


def test_every_server_in_mcp_md_has_a_comparison_row() -> None:
    repos = _mcp_md_server_repos()
    assert len(repos) >= 4
    linked = set()
    for row in _table_rows()[1:]:
        match = ROW_LINK.match(row)
        if match:
            linked.add(match.group(1))
    missing = [repo for repo in repos if repo not in linked]
    assert not missing, f"in docs/mcp.md but not in comparison.md: {missing}"


def _mcp_md_server_row(repo: str) -> str:
    text = MCP_DOC.read_text(encoding="utf-8")
    section = text.split("## How APYROBO fits with other robot MCP servers", 1)[1]
    section = section.split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if f"]({repo})" in line]
    assert len(rows) == 1, f"expected one row for {repo}"
    return rows[0]


def test_mcp_md_nav2_row_says_out_of_range_speeds_are_refused() -> None:
    # nav2_mcp_server's validate_numeric_range raises on a back-up speed
    # above max_backup_speed (1.0 m/s); it does not clamp it.
    row = _mcp_md_server_row("https://github.com/ajtudela/nav2_mcp_server")
    assert "capped" not in row
    assert "refused" in row and "1.0 m/s" in row


def test_mcp_md_amazing_row_says_the_clamp_covers_publish_message_only() -> None:
    row = _mcp_md_server_row("https://github.com/proxi666/amazing-ros2-mcp")
    assert "`publish_message`" in row
    assert "`call_service`" in row and "`send_action_goal`" in row


def test_openrua_entry_is_a_terminal_approach_and_quotes_its_safety_line() -> None:
    text = DOC.read_text(encoding="utf-8")
    section = text.split("## Which robot MCP server fits you", 1)[1]
    section = section.split("\n---", 1)[0]
    entry = section.split("### Not an MCP server: a coding agent with a terminal", 1)[1]
    # Not a row of the MCP server table, which starts each row with "| ".
    assert all("OpenRUA" not in row for row in _table_rows())
    assert "](https://github.com/terminalworld/OpenRUA)" in entry
    assert COMMIT.search(entry)
    assert '"Neither check establishes safe physical operation;' in entry
    assert "APYROBO cannot bound an\nagent that has a shell" in entry


def test_mjguard_row_quotes_its_geometric_envelope() -> None:
    rows = [r for r in _table_rows() if r.startswith("| [mjguard]")]
    assert len(rows) == 1
    assert "https://pypi.org/project/mjguard/)" in rows[0]
    assert "the envelope is geometric" in rows[0]
    assert rows[0].rstrip().endswith("| Apache-2.0 |")


def test_moveit_pro_section_names_version_and_quotes_its_limits() -> None:
    text = DOC.read_text(encoding="utf-8")
    section = text.split("### Not open source: MoveIt Pro's MCP server", 1)[1]
    section = section.split("\n---", 1)[0]
    assert "https://docs.picknik.ai/how_to/programmatic_sdks/mcp_server/" in section
    assert "10.2 or newer" in section
    assert "the server adds no\nconfirmation prompt" in section
    assert "best effort, not an\nemergency stop" in section


def test_apyrobo_limits_cell_says_no_go_zones_can_be_polygons() -> None:
    row = _table_rows()[0]
    limits = row.split(" | ")[3]
    assert "rectangular no-go zones" not in limits
    assert "polygons in a `--policy-file`" in limits
    assert "rectangular allowed areas" not in limits
    assert "allowed areas (rectangles, or polygons in a `--policy-file`" in limits


def test_opc_ua_robotics_section_links_nuget_and_says_where_limits_live() -> None:
    text = DOC.read_text(encoding="utf-8")
    heading = "### Not ROS: the OPC Foundation's OPC UA robotics MCP tools"
    section = text.split(heading, 1)[1]
    section = section.split("\n---", 1)[0]
    # Not a row of the MCP server table: it is a NuGet package, not a repo.
    assert all("Opc.Ua.Mcp.Robotics" not in row for row in _table_rows())
    nuget = "https://www.nuget.org/packages/OPCFoundation.NetStandard.Opc.Ua.Mcp.Robotics/"
    assert nuget in section
    assert "`IntentFailureEnum`" in section
    assert "whatever\nthe controller enforces" in section
    assert "does not speak OPC UA" in section


def test_agent_interlock_section_links_pypi_and_states_its_limits() -> None:
    text = DOC.read_text(encoding="utf-8")
    heading = "### Not robot-specific: agent-interlock, a gate for any agent tool call"
    section = text.split(heading, 1)[1]
    section = section.split("\n---", 1)[0]
    # A gate for any tool call, not a robot MCP server: not a table row.
    assert all("Agent-interlock" not in row for row in _table_rows())
    assert "https://pypi.org/project/mcm-agent-interlock/" in section
    assert "https://github.com/McMDMC/Agent-interlock" in section
    assert '"Not a safety component."' in section
    assert "not path supervision" in section
    assert "1.1.0" in section
    assert "`--check-zones-during-move`" in section
    assert "latches nothing" in section


def test_rosmonitoring_entry_is_a_ros_side_layer_and_says_untested_together() -> None:
    text = DOC.read_text(encoding="utf-8")
    paragraphs = [p for p in text.split("\n\n") if p.startswith("A monitor on the ROS side")]
    assert len(paragraphs) == 1
    entry = " ".join(paragraphs[0].split())
    # Monitors ROS 2 actions, not a robot MCP server: not a table row.
    assert all("ROSMonitoring" not in row for row in _table_rows())
    assert "](https://arxiv.org/pdf/2611.22407)" in entry
    assert '"Before a goal reaches the server, the monitor can reject it directly"' in entry
    assert "is in simulation" in entry
    assert "its code not read" in entry
    assert "We have not tested the two together." in entry
    links = text.split("## Links", 1)[1]
    assert "https://github.com/GiacomoPaltrinieri/ROSMonitoring/tree/ros2" in links


def test_mcp_ros2_row_names_its_limits_and_raw_calls() -> None:
    rows = [r for r in _table_rows() if "yurirocha15/mcp-ros2" in r]
    assert len(rows) == 1
    row = rows[0]
    assert "(22db524;" in row
    for flag in ("`--read-only`", "`--allow`", "`--deny`", "`--confirm`"):
        assert flag in row
    assert "no speed or zone limits" in row
    cells = [c.strip() for c in row.strip("|").split(" | ")]
    assert cells[4].startswith("Yes: `publish`")


def test_qerra_core_entry_is_a_cmd_vel_gate_and_quotes_its_limits() -> None:
    text = DOC.read_text(encoding="utf-8")
    paragraphs = [
        p for p in text.split("\n\n") if p.startswith("A gate on the velocity command")
    ]
    assert len(paragraphs) == 1
    entry = " ".join(paragraphs[0].split())
    # A cmd_vel gate behind Nav2, not a robot MCP server: not a table row.
    assert all("qerra" not in row.lower() for row in _table_rows())
    assert "](https://index.ros.org/p/qerra_core/)" in entry
    assert "2.5.0" in entry and "23 December 2026" in entry
    assert "`cmd_vel_in`" in entry and "`cmd_vel_out`" in entry
    assert '"watchdog liveness (150 ms)"' in entry
    assert '"It is not a certified safety system, it has not been tested on hardware"' in entry
    assert "The two can stack" in entry
    assert "We have not tested the two together." in entry
    assert "safer" not in entry
    links = text.split("## Links", 1)[1]
    assert "https://index.ros.org/p/qerra_core/" in links
