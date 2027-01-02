"""Two apyrobo mcp servers on one robot: the second is refused motion.

Motion is one call at a time inside a server; the robot lock makes it one
server at a time on a machine, for robots outside the process.
"""
from __future__ import annotations

import gc
import os
import subprocess
import sys
import tempfile
import textwrap

import pytest

from apyrobo.core.adapters import MockAdapter, register_adapter_class
from apyrobo.mcp_server import build_server
from apyrobo.robot_lock import RobotInUseError, RobotLock, lock_path, needs_lock

# A robot "outside the process" as far as the lock is concerned, but backed
# by the mock adapter so no ROS is needed.
register_adapter_class("locktest", MockAdapter)


@pytest.fixture(autouse=True)
def lock_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


@pytest.fixture
def uri(tmp_path):
    return f"locktest://bot-{tmp_path.name}"


def initialize():
    return {
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "t", "version": "0"}},
    }


def call(name, msg_id=2, **arguments):
    return {
        "jsonrpc": "2.0", "id": msg_id, "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }


def make(robot_uri, **kwargs):
    server = build_server(robot_uri=robot_uri, agent=None, **kwargs)
    server.handle(initialize())
    return server


def text(reply):
    return reply["result"]["content"][0]["text"]


def test_the_second_server_on_a_robot_is_refused_motion(uri):
    first, second = make(uri), make(uri)
    assert not first.handle(call("move_to", x=1.0, y=0.0))["result"]["isError"]

    reply = second.handle(call("move_to", x=2.0, y=0.0))
    assert reply["result"]["isError"]
    assert text(reply).startswith("REFUSED: another apyrobo mcp server")
    assert f"pid {os.getpid()}" in text(reply)
    assert "The robot did not move." in text(reply)
    structured = reply["result"]["structuredContent"]
    assert structured["status"] == "refused"
    assert structured["code"] == "robot_in_use"
    assert structured["violation"]["pid"] == os.getpid()
    assert structured["violation"]["robot_uri"] == uri
    # The fields docs/mcp.md's Refusal codes row names.
    assert set(structured["violation"]) == {"robot_uri", "pid", "lock_file"}
    assert second.toolbox.robot._adapter._move_history == []


@pytest.mark.parametrize(
    "name, arguments",
    [("rotate", {"angle_rad": 0.5}), ("execute_task", {"task": "go to (1, 1)"})],
)
def test_rotate_and_execute_task_are_refused_too(uri, name, arguments):
    first, second = make(uri), make(uri)
    first.handle(call("move_to", x=1.0, y=0.0))
    reply = second.handle(call(name, **arguments))
    assert reply["result"]["isError"]
    assert reply["result"]["structuredContent"]["code"] == "robot_in_use"


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("robot_status", {}),
        ("list_capabilities", {}),
        ("plan_task", {"task": "go to (1, 1)"}),
        ("safety_report", {}),
        ("stop", {}),
    ],
)
def test_read_only_tools_and_stop_keep_working_on_the_second(uri, name, arguments):
    first, second = make(uri), make(uri)
    first.handle(call("move_to", x=1.0, y=0.0))
    assert not second.handle(call(name, **arguments))["result"]["isError"]


def test_the_lock_is_taken_by_the_first_motion_call_not_at_start(uri):
    idle, mover = make(uri), make(uri)
    assert not mover.handle(call("move_to", x=1.0, y=0.0))["result"]["isError"]
    assert idle.handle(call("move_to", x=1.0, y=0.0))["result"]["isError"]


def test_the_holder_keeps_moving(uri):
    first, second = make(uri), make(uri)
    first.handle(call("move_to", x=1.0, y=0.0))
    second.handle(call("move_to", x=2.0, y=0.0))
    assert not first.handle(call("move_to", x=0.5, y=0.0, msg_id=3))["result"]["isError"]


def test_released_lock_lets_the_other_server_drive(uri):
    first, second = make(uri), make(uri)
    first.handle(call("move_to", x=1.0, y=0.0))
    first.toolbox.robot_lock.release()
    assert not second.handle(call("move_to", x=2.0, y=0.0))["result"]["isError"]


def test_confirm_moves_does_not_ask_when_another_server_drives(uri):
    # Keep the first server referenced: once it is garbage collected its lock
    # goes with it, and the second server would be free to drive.
    first = make(uri)
    first.handle(call("move_to", x=1.0, y=0.0))
    gc.collect()
    second = make(uri, confirm_moves=True)
    assert second.toolbox.confirmation_prompt("move_to", {"x": 2.0, "y": 0.0}) is None


def test_in_process_robots_take_no_lock():
    first, second = make("mock://same"), make("mock://same")
    assert first.toolbox.robot_lock is None
    assert not first.handle(call("move_to", x=1.0, y=0.0))["result"]["isError"]
    assert not second.handle(call("move_to", x=2.0, y=0.0))["result"]["isError"]


@pytest.mark.parametrize(
    "robot_uri, locked",
    [
        ("mock://bot", False),
        ("gazebo://tb4", False),
        ("isaac://carter", False),
        ("ros2://turtlebot4", True),
        ("unitree://go2", True),
        ("http://10.0.0.5:8080", True),
        ("acme://plugin", True),
    ],
)
def test_which_robots_need_the_lock(robot_uri, locked):
    assert needs_lock(robot_uri) is locked


def test_different_robots_have_different_lock_files(lock_dir):
    a, b = lock_path("unitree://a"), lock_path("unitree://b")
    assert a != b
    assert a.parent == lock_dir
    assert lock_path("unitree://a") == a


def test_a_lock_held_by_another_process_names_its_pid(tmp_path):
    robot_uri = "ros2://other-process"
    holder = textwrap.dedent(
        f"""
        import sys, time
        from apyrobo.robot_lock import RobotLock
        lock = RobotLock({robot_uri!r}, directory={str(tmp_path)!r})
        lock.acquire()
        print("held", flush=True)
        sys.stdin.readline()
        """
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", holder],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert proc.stdout.readline().strip() == "held"
        mine = RobotLock(robot_uri, directory=tmp_path)
        with pytest.raises(RobotInUseError) as info:
            mine.acquire()
        assert info.value.pid == proc.pid
        assert not mine.held
    finally:
        proc.stdin.close()
        proc.wait(timeout=30)
    # The holder exited: the lock went with it.
    mine.acquire()
    assert mine.held
    assert mine.path.read_text().split()[0] == str(os.getpid())
    mine.release()


def test_acquire_twice_is_a_no_op(tmp_path):
    lock = RobotLock("ros2://twice", directory=tmp_path)
    lock.acquire()
    lock.acquire()
    assert lock.held
    lock.release()
    assert not lock.held

