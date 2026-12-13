"""apyrobo mcp --watchdog-interval: how often a move's position is checked.

The drive-time zone check (and the odometry watchdog) look at the position
the robot reports once per watchdog interval, 2 s by default. The flag and
the policy-file key ``watchdog_interval`` set it, from 0.2 to 10 seconds.
"""
from __future__ import annotations

import subprocess
import sys
import threading
import time

import pytest

from apyrobo.mcp_server import build_server, load_policy_file
from tests.test_mcp_stop_during_move import Client, text_of

# A trip raises SafetyViolation on the watchdog's timer thread.
pytestmark = pytest.mark.filterwarnings(
    "ignore::pytest.PytestUnhandledThreadExceptionWarning"
)

ZONE = {"x_min": 0.8, "y_min": 0.8, "x_max": 1.2, "y_max": 1.2}


def test_default_stays_two_seconds():
    server = build_server(robot_uri="mock://watchdog")
    assert server.toolbox.enforcer.policy.watchdog_interval == 2.0


def test_the_flag_sets_it():
    server = build_server(robot_uri="mock://watchdog", watchdog_interval=0.5)
    assert server.toolbox.enforcer.policy.watchdog_interval == 0.5


def test_the_policy_file_key_sets_it(tmp_path):
    path = tmp_path / "policy.yaml"
    path.write_text("watchdog_interval: 0.4\n")
    assert load_policy_file(path)["watchdog_interval"] == 0.4
    server = build_server(robot_uri="mock://watchdog", policy_file=path)
    assert server.toolbox.enforcer.policy.watchdog_interval == 0.4


def test_the_flag_wins_over_the_file(tmp_path):
    path = tmp_path / "policy.yaml"
    path.write_text("watchdog_interval: 5\n")
    server = build_server(robot_uri="mock://watchdog", policy_file=path, watchdog_interval=1)
    assert server.toolbox.enforcer.policy.watchdog_interval == 1.0


@pytest.mark.parametrize("value", [0.1, 0, -1, 10.5, float("nan"), float("inf")])
def test_the_flag_refuses_out_of_range(value):
    with pytest.raises(ValueError, match="--watchdog-interval must be a number of seconds "
                                         "from 0.2 to 10"):
        build_server(robot_uri="mock://watchdog", watchdog_interval=value)


@pytest.mark.parametrize("value", ["0.1", "11", "'1'", "true", "[]"])
def test_the_policy_file_key_refuses_out_of_range_or_wrong_type(tmp_path, value):
    path = tmp_path / "policy.yaml"
    path.write_text(f"watchdog_interval: {value}\n")
    with pytest.raises(ValueError, match="watchdog_interval must be a number of seconds"):
        load_policy_file(path)


def test_the_edges_are_accepted():
    for value in (0.2, 10):
        server = build_server(robot_uri="mock://watchdog", watchdog_interval=value)
        assert server.toolbox.enforcer.policy.watchdog_interval == float(value)


def test_robot_status_gives_the_interval():
    server = build_server(robot_uri="mock://watchdog", watchdog_interval=0.5)
    policy = server.toolbox.call("robot_status", {})["safety_policy"]
    assert policy["watchdog_interval_s"] == 0.5


def test_instructions_name_the_interval_when_the_check_is_on():
    server = build_server(
        robot_uri="mock://watchdog", no_go_zones=[dict(ZONE)],
        check_zones_during_move=True, watchdog_interval=0.5,
    )
    assert "while it drives (checked every 0.5 s)" in server.instructions()


def test_the_cli_refuses_a_bad_interval_with_a_message():
    result = subprocess.run(
        [sys.executable, "-m", "apyrobo.cli", "mcp", "--watchdog-interval", "0.05"],
        capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
    )
    assert result.returncode == 1
    assert "--watchdog-interval must be a number of seconds from 0.2 to 10" in result.stderr


def test_the_cli_help_lists_the_flag():
    result = subprocess.run(
        [sys.executable, "-m", "apyrobo.cli", "mcp", "--help"],
        capture_output=True, text=True, timeout=60,
    )
    assert "--watchdog-interval" in result.stdout


class CurvedDrive:
    """The mock robot, driving (0, 0) to (2, 0) over 2 s through (1, 1).

    The straight line misses the zone, so the checks before the move pass;
    the reported position is inside the zone for about 0.4 s half way.
    """

    def __init__(self, server, steps=100, step_s=0.02):
        self.robot = server.toolbox.enforcer._robot
        self.position = (0.0, 0.0)
        self.stopped = threading.Event()
        self.steps = steps
        self.step_s = step_s
        self._stop = self.robot.stop
        self.robot.move = self._move
        self.robot.stop = self._counting_stop
        self.robot.get_position = lambda: self.position

    def _move(self, x, y, speed=None):
        self.stopped.clear()
        x0, y0 = self.position
        for i in range(1, self.steps + 1):
            if self.stopped.is_set():
                return
            f = i / self.steps
            bump = 4 * f * (1 - f)
            self.position = (x0 + (x - x0) * f, y0 + (y - y0) * f + bump)
            time.sleep(self.step_s)

    def _counting_stop(self):
        self.stopped.set()
        self._stop()


def _drive(**kwargs):
    server = build_server(
        robot_uri="mock://watchdog", no_go_zones=[dict(ZONE)],
        check_zones_during_move=True, **kwargs,
    )
    robot = CurvedDrive(server)
    client = Client(server)
    try:
        client.send({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "move_to", "arguments": {"x": 2.0, "y": 0.0}},
        })
        reply = client.reply(2)
        # Read before close(): a closing client stops the robot too.
        return robot.stopped.is_set(), robot.position, reply
    finally:
        client.close()


def test_a_short_interval_catches_a_zone_the_default_misses():
    stopped, _, reply = _drive(watchdog_interval=0.2)
    assert stopped
    assert reply["result"]["structuredContent"]["code"] == "zone_entered_during_move"
    assert text_of(reply).startswith("STOPPED:")

    stopped, position, reply = _drive()  # 2 s: through the zone before the first look
    assert reply["result"]["isError"] is False, text_of(reply)
    assert not stopped
    assert position == pytest.approx((2.0, 0.0))
