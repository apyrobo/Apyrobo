"""apyrobo serve --execute never runs a task read from a malformed line.

wire-protocol.md §2.3: the reference server treats a line that is not valid
JSON as the raw text of a task and still answers it. Planning that text is
fine; executing it is not, because the line's robot_uri (and every other
field) was lost, so it would drive the server's default robot on a guess.
A Python-dict line like {'task': 'go to (2, 3)'} used to move the robot.
Each line below is planned as one drive, so only the new guard stops it.
"""

from __future__ import annotations

import io
import json

import pytest

from apyrobo import Agent, Robot
from apyrobo.orchestration.adapter import (
    MockOrchestrationAdapter,
    OrchestrationMessage,
    OrchestrationServer,
    StdioOrchestrationAdapter,
)

MALFORMED_LINES = [
    "{'task': 'go to (2, 3)'}",  # Python repr, not JSON
    '{"task": "go to (2, 3)"',  # cut off
    '["go to (2, 3)"]',  # JSON, not an object
    '{"task": ["go to (2, 3)"]}',  # task is not a string
]


def _serve_lines(lines: list[str], execute: bool = True) -> tuple[list[dict], Robot]:
    robot = Robot.discover("mock://turtlebot4")
    infile = io.StringIO("".join(line + "\n" for line in lines))
    outfile = io.StringIO()
    server = OrchestrationServer(
        StdioOrchestrationAdapter(infile=infile, outfile=outfile),
        Agent(provider="rule"),
        default_robot=robot,
        execute_tasks=execute,
    )
    server.run()
    out = [json.loads(line) for line in outfile.getvalue().splitlines() if line]
    return out, robot


def _position(robot: Robot) -> tuple[float, float]:
    pos = robot.get_position()
    return (round(pos[0], 3), round(pos[1], 3))


@pytest.mark.parametrize("line", MALFORMED_LINES)
def test_malformed_line_is_planned_but_not_executed(line: str) -> None:
    out, robot = _serve_lines([line])
    assert len(out) == 1
    meta = out[0]["metadata"]
    # §2.3 still holds: the raw text is the task and it gets an answer.
    assert meta["status"] == "planned"
    assert meta["count"] == 1
    execution = meta["execution"]
    assert execution["status"] == "failed"
    assert execution["steps_completed"] == 0
    assert "not a JSON message object" in execution["error"]
    assert "did not move" in execution["error"]
    assert _position(robot) == (0.0, 0.0)


def test_valid_line_still_executes() -> None:
    out, robot = _serve_lines(['{"task": "go to (2, 3)"}'])
    assert out[0]["metadata"]["execution"]["status"] == "completed"
    assert _position(robot) == (2.0, 3.0)


def test_valid_line_after_malformed_one_still_executes() -> None:
    out, robot = _serve_lines([MALFORMED_LINES[0], '{"task": "go to (1, 1)"}'])
    assert out[0]["metadata"]["execution"]["status"] == "failed"
    assert out[1]["metadata"]["execution"]["status"] == "completed"
    assert _position(robot) == (1.0, 1.0)


def test_plan_only_mode_answers_malformed_line_as_before() -> None:
    out, _robot = _serve_lines([MALFORMED_LINES[0]], execute=False)
    meta = out[0]["metadata"]
    assert meta == {
        "status": "planned",
        "skills": [{"skill_id": "navigate_to_0", "name": "Navigate To"}],
        "count": 1,
    }


def test_malformed_flag_is_not_on_the_wire() -> None:
    msg = OrchestrationMessage(task="x", malformed=True)
    assert "malformed" not in msg.to_dict()
    assert msg == OrchestrationMessage(task="x")


def test_object_message_is_not_malformed() -> None:
    assert not OrchestrationMessage.from_dict({"task": "go to (1, 1)"}).malformed
    assert OrchestrationMessage.from_dict({"task": 42}).malformed


def test_mock_adapter_message_marked_malformed_is_not_executed() -> None:
    robot = Robot.discover("mock://turtlebot4")
    adapter = MockOrchestrationAdapter(
        tasks=[OrchestrationMessage(task="go to (2, 3)", malformed=True)]
    )
    OrchestrationServer(
        adapter, Agent(provider="rule"), default_robot=robot, execute_tasks=True,
    ).run()
    assert adapter.sent[0].metadata["execution"]["status"] == "failed"
    assert _position(robot) == (0.0, 0.0)
