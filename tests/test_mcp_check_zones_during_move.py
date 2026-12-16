"""apyrobo mcp --check-zones-during-move: the drive-time zone check over MCP.

The target and the planned route are checked before a move is sent. With the
flag (or ``check_zones_during_move: true`` in a policy file), the position the
robot reports is also checked on each watchdog tick during the move, and a
move that enters a no-go zone or leaves the allowed areas is stopped and
reported with a code.
"""
from __future__ import annotations

import subprocess
import sys
import threading
import time

import pytest

from apyrobo.mcp_server import build_server, load_policy_file
from tests.test_mcp_stop_during_move import Client, audit_lines, task, text_of

# A trip raises SafetyViolation on the watchdog's timer thread, as the
# odometry watchdog already does.
pytestmark = pytest.mark.filterwarnings(
    "ignore::pytest.PytestUnhandledThreadExceptionWarning"
)

ZONE = {"x_min": 0.8, "y_min": 0.8, "x_max": 1.2, "y_max": 1.2}


def move(msg_id=2, x=2.0, y=0.0):
    return {
        "jsonrpc": "2.0", "id": msg_id, "method": "tools/call",
        "params": {"name": "move_to", "arguments": {"x": x, "y": y}},
    }


def status(msg_id=9):
    return {
        "jsonrpc": "2.0", "id": msg_id, "method": "tools/call",
        "params": {"name": "robot_status", "arguments": {}},
    }


class DriftingRobot:
    """The mock robot, but its move reports a curved drive through (1, 1).

    The straight line from (0, 0) to (2, 0) misses the zone, so the checks
    before the move pass; the reported positions on the way do not.
    """

    def __init__(self, server, steps=50, step_s=0.01):
        self.robot = server.toolbox.enforcer._robot
        self.position = (0.0, 0.0)
        self.stopped = threading.Event()
        self.moves = []
        self.steps = steps
        self.step_s = step_s
        self._stop = self.robot.stop
        self.robot.move = self._move
        self.robot.stop = self._counting_stop
        self.robot.get_position = lambda: self.position
        # The server's default tick is 2 s; a test does not wait that long.
        server.toolbox.enforcer.policy.watchdog_interval = 0.01

    def _move(self, x, y, speed=None):
        self.moves.append((x, y))
        self.stopped.clear()
        x0, y0 = self.position
        for i in range(1, self.steps + 1):
            if self.stopped.is_set():
                return
            f = i / self.steps
            bump = 4 * f * (1 - f)  # 0 at both ends, 1 half way
            self.position = (x0 + (x - x0) * f, y0 + (y - y0) * f + bump)
            time.sleep(self.step_s)

    def _counting_stop(self):
        self.stopped.set()
        self._stop()


@pytest.fixture
def make_client():
    clients = []

    def make(**kwargs):
        kwargs.setdefault("no_go_zones", [dict(ZONE)])
        server = build_server(robot_uri="mock://drive-time", **kwargs)
        robot = DriftingRobot(server)
        client = Client(server)
        clients.append(client)
        return server, robot, client

    yield make
    for client in clients:
        client.close()


def test_off_by_default():
    server = build_server(robot_uri="mock://drive-time")
    assert server.toolbox.enforcer.policy.check_zones_during_move is False


def test_the_flag_turns_it_on():
    server = build_server(robot_uri="mock://drive-time", check_zones_during_move=True)
    assert server.toolbox.enforcer.policy.check_zones_during_move is True


def test_the_policy_file_key_turns_it_on(tmp_path):
    path = tmp_path / "policy.yaml"
    path.write_text("check_zones_during_move: true\nno_go_zones: ['2,2,4,4']\n")
    assert load_policy_file(path)["check_zones_during_move"] is True
    server = build_server(robot_uri="mock://drive-time", policy_file=path)
    assert server.toolbox.enforcer.policy.check_zones_during_move is True


def test_the_file_saying_false_leaves_it_off(tmp_path):
    path = tmp_path / "policy.yaml"
    path.write_text("check_zones_during_move: false\n")
    server = build_server(robot_uri="mock://drive-time", policy_file=path)
    assert server.toolbox.enforcer.policy.check_zones_during_move is False


@pytest.mark.parametrize("value", ["1", "'true'", "[]", "on-ish"])
def test_the_policy_file_key_must_be_true_or_false(tmp_path, value):
    path = tmp_path / "policy.yaml"
    path.write_text(f"check_zones_during_move: {value}\n")
    with pytest.raises(ValueError, match="check_zones_during_move must be true or false"):
        load_policy_file(path)


def test_robot_status_and_instructions_say_whether_it_is_on():
    off = build_server(robot_uri="mock://drive-time", no_go_zones=[dict(ZONE)])
    on = build_server(
        robot_uri="mock://drive-time", no_go_zones=[dict(ZONE)], check_zones_during_move=True,
    )
    assert off.toolbox.call("robot_status", {})["safety_policy"][
        "check_zones_during_move"] is False
    assert on.toolbox.call("robot_status", {})["safety_policy"][
        "check_zones_during_move"] is True
    assert "while it drives" not in off.instructions()
    assert "while it drives (checked every 2 s)" in on.instructions()


def test_a_move_that_drives_into_a_zone_is_stopped_with_the_code(make_client):
    server, robot, client = make_client(check_zones_during_move=True)
    client.send(move())
    reply = client.reply(2)
    assert robot.stopped.is_set()
    assert reply["result"]["isError"] is True
    text = text_of(reply)
    assert text.startswith(
        "STOPPED: move_to was stopped by the drive-time zone check: "
        "Robot entered collision zone"
    )
    assert "not sensors" in text
    assert "Last known position: (" in text
    structured = reply["result"]["structuredContent"]
    assert structured["status"] == "stopped"
    assert structured["code"] == "zone_entered_during_move"
    assert structured["violation"]["zone"] == ZONE
    x, y = structured["violation"]["position"]
    assert 0.8 <= x <= 1.2 and 0.8 <= y <= 1.2


def test_one_failed_position_read_does_not_end_the_check(make_client):
    server, robot, client = make_client(check_zones_during_move=True)
    failed = []

    def get_position():
        # The first read after it has set off.
        if robot.position != (0.0, 0.0) and not failed:
            failed.append(robot.position)
            raise RuntimeError("odometry unavailable")
        return robot.position

    robot.robot.get_position = get_position
    client.send(move())
    reply = client.reply(2)
    assert failed
    assert reply["result"]["isError"] is True
    assert reply["result"]["structuredContent"]["code"] == "zone_entered_during_move"
    assert robot.position != pytest.approx((2.0, 0.0))


def test_without_the_flag_the_same_drive_finishes(make_client):
    server, robot, client = make_client()
    client.send(move())
    reply = client.reply(2)
    assert reply["result"]["isError"] is False
    assert not robot.stopped.is_set()
    assert robot.position == pytest.approx((2.0, 0.0))


def test_leaving_the_allowed_area_is_stopped_with_its_code(make_client):
    server, robot, client = make_client(
        no_go_zones=[],
        allowed_areas=[{"x_min": -0.5, "y_min": -0.5, "x_max": 2.5, "y_max": 0.5}],
        check_zones_during_move=True,
    )
    client.send(move())
    reply = client.reply(2)
    assert reply["result"]["isError"] is True
    assert reply["result"]["structuredContent"]["code"] == "left_allowed_area_during_move"
    assert "Robot left every allowed area during the move" in text_of(reply)


def test_the_next_move_runs_normally(make_client):
    server, robot, client = make_client(check_zones_during_move=True)
    client.send(move())
    assert text_of(client.reply(2)).startswith("STOPPED:")
    # Someone drives it back to the dock; the earlier stop does not stick.
    robot.position = (0.0, 0.0)
    client.send(move(3, 0.0, -1.0))
    reply = client.reply(3)
    assert reply["result"]["isError"] is False, text_of(reply)


def test_execute_task_drops_its_remaining_steps(make_client):
    server, robot, client = make_client(check_zones_during_move=True)
    client.send(task(text="deliver from (2, 0) to (0, 0)"))
    reply = client.reply(3)
    assert reply["result"]["isError"] is True
    assert text_of(reply).startswith("STOPPED: execute_task was stopped by the drive-time")
    assert robot.moves == [(2.0, 0.0)]


def test_the_audit_log_says_zone_stopped(make_client, tmp_path):
    log = tmp_path / "audit.jsonl"
    server, robot, client = make_client(check_zones_during_move=True, audit_log=log)
    client.send(move())
    client.reply(2)
    lines = audit_lines(log)
    assert [line["decision"] for line in lines] == ["started", "zone_stopped"]
    assert "drive-time zone check" in lines[1]["detail"]


def test_the_cli_passes_the_flag_to_the_server():
    result = subprocess.run(
        [sys.executable, "-m", "apyrobo", "mcp", "--check-zones-during-move"],
        input="", capture_output=True, text=True, timeout=60,
    )
    assert "check_zones_during_move=on" in result.stderr
    assert result.stdout == ""


def test_the_cli_says_off_without_the_flag():
    result = subprocess.run(
        [sys.executable, "-m", "apyrobo", "mcp"],
        input="", capture_output=True, text=True, timeout=60,
    )
    assert "check_zones_during_move=off" in result.stderr


def test_the_docs_say_what_the_check_is_tested_on():
    from pathlib import Path

    doc = Path(__file__).resolve().parents[1] / "docs" / "mcp.md"
    text = " ".join(doc.read_text(encoding="utf-8").split())
    section = text.split("### Check the drive, not only the plan", 1)[1]
    section = section.split("###", 1)[0]
    assert "This is tested on `mock://`" in section
    assert "tests/test_mcp_check_zones_during_move.py" in section
    # What the Nav2 test proves, and what it does not.
    assert "stops a real Nav2 drive, on a simulated TurtleBot3 in Gazebo" in section
    assert "through the Python API, not through `apyrobo mcp`" in section
    assert "It has not been tested on hardware." in section
    assert "tests/integration/test_gazebo_nav2_e2e.py" in section
    integration = (
        Path(__file__).resolve().parent / "integration" / "test_gazebo_nav2_e2e.py"
    ).read_text(encoding="utf-8")
    assert "def test_driving_into_a_zone_stops_a_running_nav2_goal(" in integration
    assert "check_zones_during_move=True" in integration
    # The speed and interval the docs quote are the test's own.
    assert "0.22 m/s, a check every 0.5 s" in section
    assert "STOP_MAX_SPEED = 0.22" in integration
    assert "ZONE_CHECK_INTERVAL_S = 0.5" in integration
