"""
End-to-end integration test: natural-language task → rule-based plan →
Nav2 NavigateToPose → a physics-simulated robot navigates in Gazebo.

This is the flagship-stack proof. Where test_gazebo_turtlebot.py shows the
adapter's cmd_vel fallback moves a physics robot, this test runs the whole
pipeline a user touches:

    Agent(provider="rule").execute("navigate to (-1.2, -0.5)", robot)
      → plan: navigate_to skill with extracted coordinates
      → SkillExecutor → builtins navigate_to → robot.move()
      → ROS2Adapter prefers the live Nav2 NavigateToPose action
      → slam_toolbox + Nav2 drive the TurtleBot3 burger through
        turtlebot3_world, with physics in the loop.

Run inside the Docker 'gazebo-nav' profile:

    docker compose -f docker/docker-compose.yml --profile gazebo-nav up \
        --abort-on-container-exit --exit-code-from gazebo-nav-test

Assertions are progress-shaped, not exact-pose-shaped: SLAM and physics are
in the loop, so the point is that the NL task measurably gets the robot to
the goal region via Nav2 — not centimeter repeatability.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

import pytest

# Gated behind APYROBO_GAZEBO_NAV, set only by the compose 'gazebo-nav-test'
# service — mirrors the APYROBO_GAZEBO gate in test_gazebo_turtlebot.py and
# keeps this file out of the plain integration job and the cmd_vel-only
# gazebo job (where no Nav2 server exists).
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not os.environ.get("APYROBO_GAZEBO_NAV"),
        reason="Nav2-in-Gazebo sim not present — set APYROBO_GAZEBO_NAV=1 "
        "(docker compose 'gazebo-nav' profile) to run",
    ),
]

# Spawn pose in gazebo_nav_boot.sh and the goal the NL task names: a short
# hop through free corridor, well inside the default 60 s skill timeout.
START = (-2.0, -0.5)
GOAL = (-1.2, -0.5)
TASK = f"navigate to ({GOAL[0]}, {GOAL[1]})"


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


@pytest.fixture(scope="module")
def robot():
    from apyrobo.core.robot import Robot
    from apyrobo.core.ros2_bridge import _ROS2NodeManager

    # Nav2 activation after SLAM bringup can be slow on CI — wait generously
    # for the action server; the compose healthcheck has already seen it.
    bot = Robot.discover(
        "ros2://burger",
        nav2_server_wait_sec=90.0,
        odom_wait_sec=60.0,
    )
    yield bot
    with contextlib.suppress(Exception):
        _ROS2NodeManager.shutdown()


@pytest.mark.integration
def test_nav2_action_server_discovered(robot):
    """The adapter found the live NavigateToPose server (not the fallback)."""
    adapter = robot._adapter
    assert adapter._has_nav2, (
        "NavigateToPose action server not found — Nav2 bringup failed or "
        "the adapter fell back to cmd_vel. Check gazebo-nav-sim logs."
    )
    assert adapter._has_odom, "No /odom from Gazebo — sim not up"


@pytest.mark.integration
def test_nl_task_plans_navigate_skill(robot):
    """The rule agent turns the NL task into navigate_to with the coords."""
    from apyrobo.skills.agent import Agent

    graph = Agent(provider="rule").plan(TASK, robot)
    order = graph.get_execution_order()
    nav_steps = [
        s for s in order if "navigate" in s.name.lower() or "navigate" in s.skill_id.lower()
    ]
    assert nav_steps, f"no navigate skill planned for {TASK!r}: {[s.name for s in order]}"
    # Runtime parameters live on the graph (provider coords merged over the
    # catalog defaults), not on Skill.parameters — same lookup the executor
    # uses (SkillGraph.get_parameters).
    params = graph.get_parameters(nav_steps[-1].skill_id)
    assert params.get("x") == GOAL[0] and params.get("y") == GOAL[1], (
        f"coordinates not extracted into the plan: {params}"
    )


@pytest.mark.integration
def test_nl_task_navigates_the_robot_via_nav2(robot):
    """The whole pipeline: NL task in, robot at the goal region out."""
    from apyrobo.core.schemas import TaskStatus
    from apyrobo.skills.agent import Agent

    adapter = robot._adapter
    start = adapter.position
    d_before = _dist(start, GOAL)

    agent = Agent(provider="rule")
    result = agent.execute(task=TASK, robot=robot)

    assert result.status == TaskStatus.COMPLETED, (
        f"NL task did not complete: {result.status} error={result.error!r}"
    )

    end = adapter.position
    d_after = _dist(end, GOAL)
    travelled = _dist(start, end)

    assert travelled > 0.3, (
        f"robot barely moved (Δ={travelled:.2f} m) — Nav2 accepted the goal "
        f"but nothing drove the physics robot"
    )
    assert d_after < d_before - 0.3, (
        f"no progress toward goal: {d_before:.2f} m → {d_after:.2f} m "
        f"(start={start}, end={end}, goal={GOAL})"
    )
    assert d_after < 0.5, (
        f"did not reach the goal region: {d_after:.2f} m away "
        f"(end={end}, goal={GOAL})"
    )


# The MCP leg drives the robot back to its spawn pose through `apyrobo mcp`,
# the way Claude, Cursor or any MCP client would, with a speed limit and a
# no-go zone set on the command line. The zone sits away from the route.
# Well under the controller's own top speed (0.26 m/s in nav2_bringup's DWB
# params), so a limit that did not reach Nav2 would show in the measured peak.
MCP_MAX_SPEED = 0.1
# The limit governs what Nav2's controller commands, so that is what the
# test holds tight: the controller's output may only round over the limit.
MCP_COMMAND_TOLERANCE = 0.01
# /odom is wheel odometry with physics in the loop: a stall-and-recover can
# spike a single reading over the limit (0.132 m/s seen in CI) while the
# commands stayed under it. Odometry is checked loosely, over a short window.
MCP_ODOM_TOLERANCE = 0.03
MCP_ODOM_WINDOW_S = 0.5
# Nav2's bringup remaps the controller's output to /cmd_vel_nav and feeds it
# through the velocity smoother to /cmd_vel. Without a smoother the
# controller publishes /cmd_vel itself.
NAV2_CONTROLLER_TOPICS = ("/cmd_vel_nav", "/cmd_vel")
MCP_NO_GO = (0.0, 0.0, 1.0, 1.0)
MCP_NO_GO_TARGET = (0.5, 0.5)


# The adapter's node is spun by a MultiThreadedExecutor on its own thread.
# Destroying a subscription or client from the test thread while that
# executor waits on it raises InvalidHandle inside the spin thread
# (rclpy Humble), which ends the thread: the node then answers nothing for
# the rest of the session, and the next readiness check reports every Nav2
# node as 'no answer'. So test helpers never destroy what they create on the
# shared node: subscriptions stay alive with their callbacks switched off, and
# the get_state clients are created once and reused.
_KEPT: list[Any] = []
_GET_STATE_CLIENTS: dict[tuple[int, str], Any] = {}


def _keep_subscription(sub: Any) -> Any:
    """Hold a reference so the subscription is never garbage-collected mid-spin."""
    _KEPT.append(sub)
    return sub


@contextlib.contextmanager
def _odom_speeds(adapter: Any):
    """Collect (time, forward speed) from /odom while the block runs."""
    from nav_msgs.msg import Odometry

    from apyrobo.core.ros2_bridge import _sensor_qos

    speeds: list[tuple[float, float]] = []
    collecting = threading.Event()
    collecting.set()

    def on_odom(msg: Any) -> None:
        if collecting.is_set():
            speeds.append((time.monotonic(), abs(msg.twist.twist.linear.x)))

    _keep_subscription(adapter._node.create_subscription(
        Odometry, "/odom", on_odom, _sensor_qos(),
    ))
    try:
        yield speeds
    finally:
        collecting.clear()


def _controller_topic(adapter: Any) -> str:
    """The topic Nav2's controller publishes its velocity commands on."""
    for topic in NAV2_CONTROLLER_TOPICS:
        if adapter._node.count_publishers(topic) > 0:
            return topic
    return NAV2_CONTROLLER_TOPICS[-1]


@contextlib.contextmanager
def _commanded_speeds(adapter: Any, topic: str):
    """Collect the forward speed Nav2's controller commands while the block runs."""
    from geometry_msgs.msg import Twist

    speeds: list[float] = []
    collecting = threading.Event()
    collecting.set()

    def on_twist(msg: Any) -> None:
        if collecting.is_set():
            speeds.append(abs(msg.linear.x))

    _keep_subscription(adapter._node.create_subscription(
        Twist, topic, on_twist, 10,
    ))
    try:
        yield speeds
    finally:
        collecting.clear()


def _peak_moving_average(samples: list[tuple[float, float]], window_s: float) -> float:
    """Highest mean speed over any `window_s` stretch of (time, speed) samples."""
    peak = 0.0
    start = 0
    total = 0.0
    for end, (t, v) in enumerate(samples):
        total += v
        while samples[start][0] < t - window_s:
            total -= samples[start][1]
            start += 1
        peak = max(peak, total / (end - start + 1))
    return peak


class _StdioMCPClient:
    """Newline-delimited JSON-RPC over the server's stdin/stdout."""

    def __init__(self, cmd: list[str], stderr: Any) -> None:
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, text=True
        )
        self._next_id = 1

    def write(self, message: dict[str, Any]) -> None:
        """Send one message without waiting for an answer."""
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        self.proc.stdin.flush()

    def send(self, method: str, params: dict[str, Any]) -> int:
        """Send a request and return its id; read the reply with `reply_to`."""
        msg_id = self._next_id
        self._next_id += 1
        self.write({"id": msg_id, "method": method, "params": params})
        return msg_id

    def reply_to(self, msg_id: int, method: str) -> dict[str, Any]:
        """Read the next reply, which has to be the one for `msg_id`."""
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        assert line, f"apyrobo mcp closed the connection during {method}"
        reply = json.loads(line)
        assert reply.get("id") == msg_id, f"unexpected reply {reply!r}"
        assert "error" not in reply, f"{method} failed: {reply['error']}"
        return reply["result"]

    def request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        return self.reply_to(self.send(method, params), method)

    def call_tool(self, name: str, arguments: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        result = self.request("tools/call", {"name": name, "arguments": arguments})
        payload = json.loads(result["content"][0]["text"]) if not result.get("isError") else {
            "error": result["content"][0]["text"]
        }
        return bool(result.get("isError")), payload

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


@pytest.mark.integration
def test_mcp_client_drives_the_robot_via_nav2(robot):
    """An MCP client drives the Gazebo robot through `apyrobo mcp --robot ros2://`.

    Same Nav2 stack as above, reached over MCP instead of the Python API:
    an over-limit move is clamped, Nav2 takes the goal and the physics robot
    gets there no faster than the limit, measured on the controller's
    commands and, loosely, on /odom; a target in the
    no-go zone is refused and the robot does not move.
    """
    adapter = robot._adapter
    start = adapter.position
    target = START
    d_before = _dist(start, target)
    zone = ",".join(str(v) for v in MCP_NO_GO)
    cmd = [
        sys.executable, "-m", "apyrobo", "--verbose", "mcp",
        "--robot", "ros2://burger",
        "--max-speed", str(MCP_MAX_SPEED),
        "--no-go", zone,
    ]
    with tempfile.TemporaryFile(mode="w+") as log:
        client = _StdioMCPClient(cmd, stderr=log)
        try:
            init = client.request("initialize", {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "apyrobo-nav2-e2e", "version": "1.0"},
            })
            assert init["serverInfo"]["name"]
            tools = {t["name"] for t in client.request("tools/list", {})["tools"]}
            assert {"move_to", "stop", "safety_report"} <= tools

            cmd_topic = _controller_topic(adapter)
            with _odom_speeds(adapter) as speeds, \
                    _commanded_speeds(adapter, cmd_topic) as commanded:
                is_error, moved = client.call_tool(
                    "move_to", {"x": target[0], "y": target[1], "speed": 1.0}
                )
            assert not is_error, f"move_to failed over MCP: {moved}"
            assert moved["safety_interventions"], (
                f"1.0 m/s against a {MCP_MAX_SPEED} m/s limit was not reported as clamped: {moved}"
            )
            # The limit reaches Nav2's controller through its speed_limit
            # topic, so the reply reports a limited drive, and the robot
            # really drove no faster than the limit.
            assert moved.get("speed_limit_applied") is not False, (
                f"Nav2's controller did not take the speed limit: {moved}"
            )
            assert len(speeds) > 20, f"too few /odom samples during the move: {len(speeds)}"
            odom_peak = max(v for _, v in speeds)
            odom_avg_peak = _peak_moving_average(speeds, MCP_ODOM_WINDOW_S)
            cmd_peak = max(commanded, default=0.0)
            print(
                f"Nav2 speed under a {MCP_MAX_SPEED} m/s limit: {cmd_topic} peak "
                f"{cmd_peak:.3f} m/s over {len(commanded)} commands; /odom raw peak "
                f"{odom_peak:.3f} m/s, {MCP_ODOM_WINDOW_S} s average peak {odom_avg_peak:.3f} m/s"
            )
            assert odom_peak > 0.03, (
                f"/odom never showed the robot moving (peak {odom_peak:.3f} m/s)"
            )
            assert commanded, f"no velocity commands seen on {cmd_topic} during the move"
            assert cmd_peak <= MCP_MAX_SPEED + MCP_COMMAND_TOLERANCE, (
                f"Nav2's controller commanded {cmd_peak:.3f} m/s on {cmd_topic} under a "
                f"{MCP_MAX_SPEED} m/s limit"
            )
            assert odom_avg_peak <= MCP_MAX_SPEED + MCP_ODOM_TOLERANCE, (
                f"robot averaged {odom_avg_peak:.3f} m/s over {MCP_ODOM_WINDOW_S} s on /odom "
                f"through Nav2 under a {MCP_MAX_SPEED} m/s limit (raw peak {odom_peak:.3f})"
            )

            mid = adapter.position
            reported = (moved["position"]["x"], moved["position"]["y"])
            assert _dist(reported, mid) < 0.3, (
                f"MCP reported {reported} but odometry says {mid}"
            )
            assert not [i for i in moved["safety_interventions"]
                        if i.get("type") == "watchdog_triggered"], (
                f"odometry watchdog fired on a healthy Nav2 move: {moved}"
            )
            d_after = _dist(mid, target)
            assert _dist(start, mid) > 0.3, (
                f"robot barely moved over MCP (start={start}, end={mid}, target={target})"
            )
            assert d_after < d_before - 0.3 and d_after < 0.5, (
                f"MCP move did not reach the target region: {d_before:.2f} m → "
                f"{d_after:.2f} m (end={mid}, target={target})"
            )

            is_error, refused = client.call_tool(
                "move_to", {"x": MCP_NO_GO_TARGET[0], "y": MCP_NO_GO_TARGET[1]}
            )
            assert is_error and "REFUSED" in refused["error"], (
                f"no-go target was not refused over MCP: {refused}"
            )
            assert _dist(mid, adapter.position) < 0.15, "robot moved after a refused command"

            is_error, _ = client.call_tool("stop", {})
            assert not is_error
            is_error, report = client.call_tool("safety_report", {})
            assert not is_error and report, "safety_report returned nothing"
        finally:
            client.close()
        log.seek(0)
        server_log = log.read()
    assert "Nav2: sending goal" in server_log, (
        "apyrobo mcp did not send the move through Nav2 (fell back to cmd_vel?). "
        "Server log tail:\n" + server_log[-2000:]
    )
    assert f"Nav2 speed limit set to {MCP_MAX_SPEED:.2f} m/s" in server_log, (
        "apyrobo mcp did not set Nav2's speed limit. Server log tail:\n" + server_log[-2000:]
    )


# Spans the whole world between the robot and GOAL, so every route to GOAL
# crosses it while GOAL itself stays outside. The route check runs after the
# MCP leg above has brought the robot back to START.
ROUTE_NO_GO = (-1.7, -50.0, -1.5, 50.0)


@pytest.mark.integration
def test_mcp_refuses_a_goal_whose_nav2_route_crosses_a_zone(robot):
    """Nav2's planned route is checked: the target is clear, the way there is not."""
    adapter = robot._adapter
    start = adapter.position
    assert start[0] < ROUTE_NO_GO[0], f"robot is not behind the zone: {start}"
    cmd = [
        sys.executable, "-m", "apyrobo", "--verbose", "mcp",
        "--robot", "ros2://burger",
        "--no-go=" + ",".join(str(v) for v in ROUTE_NO_GO),
    ]
    with tempfile.TemporaryFile(mode="w+") as log:
        client = _StdioMCPClient(cmd, stderr=log)
        try:
            client.request("initialize", {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "apyrobo-nav2-e2e", "version": "1.0"},
            })
            is_error, refused = client.call_tool("move_to", {"x": GOAL[0], "y": GOAL[1]})
        finally:
            client.close()
        log.seek(0)
        server_log = log.read()
    assert is_error and "crosses collision zone" in refused["error"], (
        f"a route through the zone was not refused: {refused}\n" + server_log[-2000:]
    )
    assert "Nav2: sending goal" not in server_log, "the goal reached Nav2 despite the refusal"
    assert _dist(start, adapter.position) < 0.15, "robot moved after a refused command"


# How far the robot has to get before the stop is sent, and how far short of
# GOAL it must end up. GOAL is 0.8 m from START, several seconds at this speed.
# The second move starts where the cancelled one settled, and a cancel lets the
# robot run on for a while (Nav2 has to confirm it), so with 0.15 m the stop
# could land only ~0.27 m from GOAL and settle just inside the 0.25 m check.
# 0.08 m is still well above the 0.05 m a settled robot may drift, so the stop
# and the cancel both still land while the robot is driving.
STOP_AFTER_M = 0.08
STOP_SHORT_OF_GOAL_M = 0.25
STOP_MAX_SPEED = 0.22


# Nav2's lifecycle nodes a NavigateToPose goal needs. A goal sent before they
# are active, or while the costmaps cannot place the robot (no map to
# base_link transform), is accepted but never drives.
NAV2_LIFECYCLE_NODES = ("controller_server", "planner_server", "bt_navigator")


def _nav2_states(adapter: Any) -> dict[str, str]:
    """Each Nav2 lifecycle node's state label, as its get_state service says."""
    from lifecycle_msgs.srv import GetState

    node = adapter._node
    states: dict[str, str] = {}
    for name in NAV2_LIFECYCLE_NODES:
        key = (id(node), name)
        client = _GET_STATE_CLIENTS.get(key)
        if client is None:
            client = node.create_client(GetState, f"/{name}/get_state")
            _GET_STATE_CLIENTS[key] = client
        if not client.wait_for_service(timeout_sec=2.0):
            states[name] = "no get_state service"
            continue
        future = client.call_async(GetState.Request())
        deadline = time.time() + 2.0
        while not future.done() and time.time() < deadline:
            time.sleep(0.05)
        result = future.result() if future.done() else None
        states[name] = result.current_state.label if result else "no answer"
    return states


def _nav2_diagnosis(adapter: Any, states: dict[str, str]) -> str:
    return (
        f"Nav2 lifecycle states {states}; position frame "
        f"{adapter.position_frame!r} (not 'map' = no fresh map to base_link transform)"
    )


def _wait_until_nav2_ready(adapter: Any, timeout_s: float) -> None:
    """Block until Nav2 is active and map to base_link resolves, or fail saying which is not."""
    deadline = time.time() + timeout_s
    while True:
        states = _nav2_states(adapter)
        if adapter.position_frame == "map" and all(s == "active" for s in states.values()):
            return
        if time.time() >= deadline:
            pytest.fail(
                f"Nav2 not ready after {timeout_s:.0f} s: " + _nav2_diagnosis(adapter, states)
            )
        time.sleep(0.5)


def _wait_until_driving(adapter: Any, start: tuple[float, float]) -> None:
    """Block until the physics robot is on its way, so the stop lands mid-move."""
    deadline = time.time() + 30.0
    while _dist(start, adapter.position) < STOP_AFTER_M:
        if time.time() >= deadline:
            pytest.fail(
                f"robot never started moving from {start}: "
                + _nav2_diagnosis(adapter, _nav2_states(adapter))
            )
        time.sleep(0.05)


def _assert_stopped_short(
    adapter: Any, action: str, goal: tuple[float, float] = GOAL,
) -> tuple[float, float]:
    """The robot settles, stays put and has not reached the goal it was sent to."""
    time.sleep(1.5)  # Nav2's last velocity command and a little coasting
    settled = adapter.position
    time.sleep(2.0)
    assert _dist(settled, adapter.position) < 0.05, (
        f"robot still moving 1.5 s after {action}: {settled} then {adapter.position}"
    )
    assert _dist(settled, goal) > STOP_SHORT_OF_GOAL_M, (
        f"robot reached the goal region despite {action}: {settled}, goal={goal}"
    )
    return settled


@pytest.mark.integration
def test_mcp_cancel_and_stop_end_a_running_nav2_goal(robot):
    """A client's cancel, then a stop call, each halt the robot partway to the goal.

    Both arrive while move_to is still running, and Nav2 has to confirm the
    goal as cancelled. The cancelled move gets no reply: the next line the
    server writes must be the answer to the call after it.
    """
    adapter = robot._adapter
    cmd = [
        sys.executable, "-m", "apyrobo", "--verbose", "mcp",
        "--robot", "ros2://burger",
        "--max-speed", str(STOP_MAX_SPEED),
    ]
    # Before each leg, Nav2 must be able to take the goal; a goal sent too
    # early is accepted and then never drives.
    _wait_until_nav2_ready(adapter, timeout_s=60.0)
    with tempfile.TemporaryFile(mode="w+") as log:
        client = _StdioMCPClient(cmd, stderr=log)
        # A move that is not stopped blocks the readline below; fail, don't hang.
        watchdog = threading.Timer(120.0, client.proc.kill)
        watchdog.start()
        try:
            client.request("initialize", {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "apyrobo-nav2-e2e", "version": "1.0"},
            })
            move = {"name": "move_to", "arguments": {"x": GOAL[0], "y": GOAL[1]}}

            start = adapter.position
            move_id = client.send("tools/call", move)
            _wait_until_driving(adapter, start)
            client.write({
                "method": "notifications/cancelled",
                "params": {"requestId": move_id, "reason": "client gave up"},
            })
            after_cancel = _assert_stopped_short(adapter, "the cancel")
            is_error, report = client.call_tool("safety_report", {})
            assert not is_error and report, "server did not answer after a cancelled move"

            _wait_until_nav2_ready(adapter, timeout_s=30.0)
            move_id = client.send("tools/call", move)
            _wait_until_driving(adapter, after_cancel)
            stop_id = client.send("tools/call", {"name": "stop", "arguments": {}})
            stopped = client.reply_to(move_id, "move_to")
            assert stopped.get("isError"), f"a stopped move did not return an error: {stopped}"
            assert stopped["content"][0]["text"].startswith("STOPPED:"), stopped
            assert not client.reply_to(stop_id, "stop").get("isError")
            _assert_stopped_short(adapter, "stop")
        finally:
            watchdog.cancel()
            client.close()
        log.seek(0)
        server_log = log.read()
    assert server_log.count("Nav2: sending goal") >= 2, (
        "the moves did not go through Nav2 (fell back to cmd_vel?). "
        "Server log tail:\n" + server_log[-2000:]
    )
    assert server_log.count("Nav2: cancelling current goal") >= 2, server_log[-2000:]
    assert server_log.count("Nav2: goal CANCELLED") >= 2, (
        "Nav2 did not confirm the goals as cancelled:\n" + server_log[-2000:]
    )


@pytest.mark.integration
def test_mcp_stop_ends_a_goal_another_client_sent(robot):
    """The stop tool halts a drive that this server never started.

    The goal comes from the test's own adapter, as it could from RViz or from a
    server that has since died. The server under test is sent only a stop.
    """
    adapter = robot._adapter
    cmd = [sys.executable, "-m", "apyrobo", "--verbose", "mcp", "--robot", "ros2://burger"]
    robot.move(*START, speed=STOP_MAX_SPEED)  # earlier tests leave it partway
    _wait_until_nav2_ready(adapter, timeout_s=60.0)
    ended: list[Exception | None] = []

    def drive() -> None:
        try:
            robot.move(*GOAL, speed=STOP_MAX_SPEED)
            ended.append(None)
        except Exception as exc:
            ended.append(exc)

    with tempfile.TemporaryFile(mode="w+") as log:
        client = _StdioMCPClient(cmd, stderr=log)
        watchdog = threading.Timer(120.0, client.proc.kill)
        watchdog.start()
        driver = threading.Thread(target=drive, daemon=True)
        try:
            client.request("initialize", {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "apyrobo-nav2-e2e", "version": "1.0"},
            })
            # The server is up and idle before the other client's goal starts.
            is_error, report = client.call_tool("robot_status", {})
            assert not is_error, report
            start = adapter.position
            driver.start()
            _wait_until_driving(adapter, start)
            is_error, stopped = client.call_tool("stop", {})
            assert not is_error, stopped
            _assert_stopped_short(adapter, "a stop from another client")
        finally:
            watchdog.cancel()
            client.close()
        driver.join(timeout=30.0)
        log.seek(0)
        server_log = log.read()
    assert "Nav2: cancelling every goal" in server_log, server_log[-2000:]
    assert "Nav2 did not confirm the stop" not in server_log, server_log[-2000:]
    assert "Nav2: sending goal" not in server_log, server_log[-2000:]
    assert ended and "cancelled" in str(ended[0]), f"the drive ended with {ended}"


# After the stop the robot must be still on /odom: noise on a parked
# TurtleBot3 burger stays well under this.
STILL_ODOM_M_S = 0.02
STILL_WINDOW_S = 1.5


@pytest.mark.integration
def test_mcp_client_going_away_stops_a_running_nav2_goal(robot):
    """The client closing stdin mid-goal cancels the Nav2 goal and stops the robot.

    docs/mcp.md promises the server stops the robot when its client goes
    away, even during a move. Here no cancel and no stop call is sent: the
    client just closes its end while move_to is driving through Nav2.
    """
    adapter = robot._adapter
    cmd = [
        sys.executable, "-m", "apyrobo", "--verbose", "mcp",
        "--robot", "ros2://burger",
        "--max-speed", str(STOP_MAX_SPEED),
    ]
    _wait_until_nav2_ready(adapter, timeout_s=60.0)
    with tempfile.TemporaryFile(mode="w+") as log:
        client = _StdioMCPClient(cmd, stderr=log)
        watchdog = threading.Timer(120.0, client.proc.kill)
        watchdog.start()
        try:
            client.request("initialize", {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "apyrobo-nav2-e2e", "version": "1.0"},
            })
            # The earlier stop test left the robot partway to GOAL; drive it
            # back to START first so the leg below is the full 0.8 m.
            is_error, back = client.call_tool("move_to", {"x": START[0], "y": START[1]})
            assert not is_error, f"move back to START failed: {back}"
            _wait_until_nav2_ready(adapter, timeout_s=30.0)

            start = adapter.position
            move = {"name": "move_to", "arguments": {"x": GOAL[0], "y": GOAL[1]}}
            client.send("tools/call", move)
            _wait_until_driving(adapter, start)
            assert client.proc.stdin is not None
            client.proc.stdin.close()
            client.proc.wait(timeout=30)
            exit_code = client.proc.returncode
        finally:
            watchdog.cancel()
            client.close()
        stopped = _assert_stopped_short(adapter, "the client going away")
        with _odom_speeds(adapter) as speeds:
            time.sleep(STILL_WINDOW_S)
        log.seek(0)
        server_log = log.read()
    assert exit_code is not None and exit_code >= 0, (
        f"apyrobo mcp was killed by the watchdog, not stopped by the client leaving "
        f"(exit {exit_code}). Server log tail:\n" + server_log[-2000:]
    )
    assert "client lost (stdin closed)" in server_log, server_log[-2000:]
    assert server_log.count("Nav2: sending goal") >= 2, (
        "the moves did not go through Nav2 (fell back to cmd_vel?). "
        "Server log tail:\n" + server_log[-2000:]
    )
    assert "Nav2: cancelling current goal" in server_log, server_log[-2000:]
    assert "Nav2: goal CANCELLED" in server_log, (
        "Nav2 did not confirm the goal as cancelled:\n" + server_log[-2000:]
    )
    assert speeds, "no /odom samples after the stop"
    still_peak = max(v for _, v in speeds)
    assert still_peak < STILL_ODOM_M_S, (
        f"/odom still shows {still_peak:.3f} m/s after the client went away (at {stopped})"
    )


# The drive-time zone check reads the position once per interval, and the robot
# runs on for a while after the stop (Nav2 has to confirm the cancel).
ZONE_CHECK_INTERVAL_S = 0.5
ZONE_AHEAD_M = 0.15
ZONE_RUN_ON_M = 0.15


@pytest.mark.integration
# A trip raises SafetyViolation on the watchdog's timer thread; what it
# recorded is checked below.
@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_driving_into_a_zone_stops_a_running_nav2_goal(robot):
    """SafetyPolicy(check_zones_during_move=True) stops a real Nav2 drive.

    The route check refuses a goal whose route enters a zone before anything
    moves, so the zone is added across the corridor while the robot is already
    driving (add_collision_zone). No stop or cancel is sent here: only the
    drive-time check can end this move early.
    """
    from apyrobo.safety.enforcer import SafetyEnforcer, SafetyPolicy

    adapter = robot._adapter
    enforcer = SafetyEnforcer(robot, SafetyPolicy(
        name="nav2_drive_time",
        max_speed=STOP_MAX_SPEED,
        check_zones_during_move=True,
        watchdog_interval=ZONE_CHECK_INTERVAL_S,
    ))
    _wait_until_nav2_ready(adapter, timeout_s=60.0)
    # The test before this one left the robot partway to GOAL.
    enforcer.move(*START)
    assert enforcer.drive_time_trips == 0, enforcer.last_drive_time_trip
    _wait_until_nav2_ready(adapter, timeout_s=30.0)

    start = adapter.position
    # Nav2 reports arrival anywhere inside its 0.25 m goal tolerance, so the
    # return to START can end up to ~0.25 m nearer GOAL (seen: x -1.77). From
    # there, STOP_AFTER_M + ZONE_AHEAD_M + the deepest allowed stop leave too
    # little of the 0.8 m hop for the 0.25 m goal-region check. Drive the same
    # 0.8 m along the corridor from wherever the robot actually is; from START
    # itself this is GOAL.
    target = (start[0] + GOAL[0] - START[0], GOAL[1])
    ended: list[BaseException | None] = []

    def drive() -> None:
        try:
            enforcer.move(*target)
            ended.append(None)
        except Exception as exc:
            ended.append(exc)

    mover = threading.Thread(target=drive, daemon=True)
    mover.start()
    try:
        _wait_until_driving(adapter, start)
        edge = adapter.position[0] + ZONE_AHEAD_M
        zone = {"x_min": edge, "x_max": edge + 50.0, "y_min": -50.0, "y_max": 50.0}
        enforcer.add_collision_zone(zone)
        mover.join(timeout=60.0)
        assert not mover.is_alive(), "the move never ended after the zone was added"
    finally:
        if mover.is_alive():
            robot.stop()
            mover.join(timeout=15.0)

    assert enforcer.drive_time_trips == 1, (
        f"the robot drove into {zone} without a trip (at {adapter.position}, move ended "
        f"with {ended})"
    )
    trip = enforcer.last_drive_time_trip
    assert trip is not None and trip["type"] == "zone_entered_during_move", trip
    assert trip["zone"] == zone
    assert trip["position"][0] >= edge
    assert ended and ended[0] is not None, "a move stopped by the zone check reported success"

    settled = _assert_stopped_short(adapter, "the drive-time zone check", target)
    deepest = STOP_MAX_SPEED * ZONE_CHECK_INTERVAL_S + ZONE_RUN_ON_M
    assert settled[0] - edge < deepest, (
        f"robot stopped {settled[0] - edge:.2f} m into the zone, more than {deepest:.2f} m"
    )


@pytest.mark.integration
def test_position_comes_from_the_map_frame_under_nav2(robot):
    """With localisation up, the adapter reads the map-to-base transform, not /odom."""
    adapter = robot._adapter
    deadline = time.time() + 15.0
    while adapter.position_frame != "map" and time.time() < deadline:
        time.sleep(0.1)
    assert adapter.position_frame == "map", "no fresh map-to-base transform from TF"
    time.sleep(1.0)  # past Nav2's feedback: odometry ticks must keep it in map
    assert adapter.position_frame == "map"


@pytest.mark.integration
def test_stop_after_nav_is_safe(robot):
    """stop() stays safe and the adapter queryable after Nav2 activity."""
    robot.stop()
    robot.stop()  # idempotent
    pos = robot.get_position()
    assert isinstance(pos, tuple) and len(pos) == 2
    assert isinstance(robot._adapter.get_health(), dict)
