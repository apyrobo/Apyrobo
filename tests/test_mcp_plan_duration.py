"""plan_task says how long the drives in a plan would take, before any move.

The estimate is the straight-line distance of each drive divided by the speed
the policy lets it run at. Over --max-move-seconds, the plan says execute_task
would be stopped at that limit. When the robot plans its own route or picks its
own speed (ros2:// through Nav2), there is no estimate and the plan says why.
"""

from __future__ import annotations

import json

from apyrobo.mcp_server import build_server


def call(server, name, arguments=None):
    msg = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments or {}},
    }
    result = server.handle(msg)["result"]
    return result["isError"], result["content"][0]["text"]


def plan(server, task):
    is_error, text = call(server, "plan_task", {"task": task})
    assert not is_error, text
    return json.loads(text)


def position(server):
    return json.loads(call(server, "robot_status")[1])["position"]


def test_one_drive_is_distance_over_the_policy_speed():
    server = build_server("mock://turtlebot4", max_speed=0.5)
    start = position(server)
    result = plan(server, "go to (3, 4)")
    estimate = result["duration_estimate"]
    distance = ((3 - start["x"]) ** 2 + (4 - start["y"]) ** 2) ** 0.5
    assert estimate["drives"] == [
        {
            "step": 1,
            "distance_m": round(distance, 2),
            "speed_m_s": 0.5,
            "estimated_seconds": round(distance / 0.5, 1),
        }
    ]
    assert estimate["estimated_seconds"] == round(distance / 0.5, 1)
    assert estimate["note"].startswith("An estimate:")
    assert "stopped_at_seconds" not in estimate
    assert position(server) == start, "plan_task never moves the robot"


def test_a_speed_over_the_limit_is_estimated_at_the_limit():
    server = build_server("mock://turtlebot4", max_speed=0.5)
    estimate = plan(server, "go to (3, 4) at speed 2")["duration_estimate"]
    assert estimate["drives"][0]["speed_m_s"] == 0.5


def test_a_slower_speed_in_the_task_is_used():
    server = build_server("mock://turtlebot4", max_speed=0.5)
    estimate = plan(server, "go to (3, 4) at speed 0.25")["duration_estimate"]
    assert estimate["drives"][0]["speed_m_s"] == 0.25


def test_each_drive_starts_where_the_last_one_ended():
    server = build_server("mock://turtlebot4", max_speed=0.5)
    result = plan(server, "deliver the package from (1, 1) to (5, 1) at speed 0.2")
    drives = result["duration_estimate"]["drives"]
    assert [d["step"] for d in drives] == [
        n for n, s in enumerate(result["steps"], start=1) if s["skill_id"].startswith("navigate_to")
    ]
    assert drives[-1]["distance_m"] == 4.0
    assert drives[-1]["estimated_seconds"] == 20.0
    total = sum(d["estimated_seconds"] for d in drives)
    assert abs(result["duration_estimate"]["estimated_seconds"] - total) <= 0.1


def test_over_max_move_seconds_says_it_would_be_stopped():
    server = build_server("mock://turtlebot4", max_speed=0.5, max_move_seconds=5)
    estimate = plan(server, "go to (3, 4)")["duration_estimate"]
    assert estimate["estimated_seconds"] > 5
    assert estimate["stopped_at_seconds"] == 5
    assert "--max-move-seconds limit of 5 s" in estimate["note"]


def test_under_max_move_seconds_adds_nothing():
    server = build_server("mock://turtlebot4", max_speed=0.5, max_move_seconds=60)
    estimate = plan(server, "go to (3, 4)")["duration_estimate"]
    assert "stopped_at_seconds" not in estimate


def test_nav2_gives_no_estimate_and_says_why():
    server = build_server("mock://turtlebot4", max_speed=0.5)
    adapter = server.toolbox.robot._adapter
    adapter.speed_limit_applies = False
    adapter.plans_own_path = True
    estimate = plan(server, "go to (3, 4)")["duration_estimate"]
    assert estimate["estimated_seconds"] is None
    assert "drives" not in estimate
    assert "plans its own route" in estimate["note"]
    assert "Nav2" in estimate["note"]


def test_a_plan_without_a_drive_has_no_estimate():
    server = build_server("mock://turtlebot4")
    assert "duration_estimate" not in plan(server, "rotate 90 degrees")


def test_a_refused_plan_has_no_estimate():
    zone = {"x_min": 2.0, "y_min": 2.0, "x_max": 4.0, "y_max": 4.0}
    server = build_server("mock://turtlebot4", no_go_zones=[zone])
    result = plan(server, "go to (3, 3)")
    assert result["can_proceed"] is False
    assert "duration_estimate" not in result
