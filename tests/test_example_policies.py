"""The example policies in examples/policies/ load and do what their comments say."""

from __future__ import annotations

import io
import json
from argparse import Namespace
from pathlib import Path

import pytest

from apyrobo import mcp_selftest
from apyrobo.mcp_server import build_server, load_policy_file
from apyrobo.safety.enforcer import zone_inner_point

POLICY_DIR = Path(__file__).resolve().parent.parent / "examples" / "policies"
POLICIES = sorted(POLICY_DIR.glob("*.yaml"))


def call(server, name, arguments=None):
    resp = server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": name, "arguments": arguments or {}},
    })
    return resp["result"]


def zone_center(zone):
    return zone_inner_point(zone)


def test_five_example_policies_ship():
    assert [p.name for p in POLICIES] == [
        "home_known_spots.yaml", "home_stairs.yaml", "l_shaped_flat.yaml",
        "lab_bench.yaml", "warehouse_aisle.yaml",
    ]


@pytest.mark.parametrize("path", POLICIES, ids=lambda p: p.stem)
def test_example_loads_with_named_zones_and_limits(path):
    cfg = load_policy_file(path)
    assert cfg["name"]
    assert 0 < cfg["max_speed"] < 1.0
    assert cfg["max_angular_speed"] > 0
    assert any("name" in z for z in cfg["no_go_zones"])
    # Each file explains the zone shapes and the target-only behaviour.
    text = path.read_text()
    assert "axis-aligned rectangle" in text
    assert "polygon (points:" in text
    assert "polygons are not supported" not in text
    assert "TARGET point" in text


@pytest.mark.parametrize("path", POLICIES, ids=lambda p: p.stem)
def test_example_refuses_a_move_into_each_zone(path):
    cfg = load_policy_file(path)
    srv = build_server(policy_file=path)
    for zone in cfg["no_go_zones"]:
        x, y = zone_center(zone)
        res = call(srv, "move_to", {"x": x, "y": y})
        assert res["isError"] is True, zone
        if "name" in zone:
            assert zone["name"] in res["content"][0]["text"]


@pytest.mark.parametrize("path", POLICIES, ids=lambda p: p.stem)
def test_example_clamps_an_over_limit_move(path):
    cfg = load_policy_file(path)
    srv = build_server(policy_file=path)
    res = call(srv, "move_to", {"x": 0.5, "y": -0.5, "speed": 5.0})
    assert not res.get("isError"), res
    moved = json.loads(res["content"][0]["text"])
    assert moved["status"] == "moved"
    assert moved["safety_interventions"] == [{
        "type": "speed_clamped", "requested": 5.0,
        "enforced": cfg["max_speed"], "max_allowed": cfg["max_speed"],
    }]


def test_warehouse_example_refuses_a_target_off_the_allowed_floor():
    path = POLICY_DIR / "warehouse_aisle.yaml"
    cfg = load_policy_file(path)
    assert [a["name"] for a in cfg["allowed_areas"]] == ["aisle-floor"]
    srv = build_server(policy_file=path)
    res = call(srv, "move_to", {"x": 100.0, "y": 0.0})
    assert res["isError"] is True
    assert "outside every allowed area" in res["content"][0]["text"]


def test_home_known_spots_keeps_moves_in_the_named_rooms():
    path = POLICY_DIR / "home_known_spots.yaml"
    cfg = load_policy_file(path)
    assert cfg["max_speed"] == 0.3
    assert [a["name"] for a in cfg["allowed_areas"]] == [
        "living-room", "kitchen", "hallway",
    ]
    assert [z["name"] for z in cfg["no_go_zones"]] == ["stairs-top"]
    srv = build_server(policy_file=path)

    # A target outside every room is refused and the robot stays at the dock.
    res = call(srv, "move_to", {"x": 10.0, "y": 0.0})
    assert res["isError"] is True
    assert "outside every allowed area" in res["content"][0]["text"]

    # A 1 m/s request is clamped to 0.3 m/s, living room to kitchen.
    res = call(srv, "move_to", {"x": 6.5, "y": 0.0, "speed": 1.0})
    assert not res.get("isError"), res
    moved = json.loads(res["content"][0]["text"])
    assert moved["status"] == "moved"
    assert moved["safety_interventions"][0]["enforced"] == 0.3

    # From the kitchen, the straight line to the hallway's far corner cuts
    # across space outside the rooms, so mock:// refuses it.
    res = call(srv, "move_to", {"x": 1.5, "y": 6.0})
    assert res["isError"] is True

    # stop is always allowed.
    res = call(srv, "stop")
    assert not res.get("isError"), res


def test_home_stairs_polygon_zone_refuses_inside_and_allows_beside():
    path = POLICY_DIR / "home_stairs.yaml"
    cfg = load_policy_file(path)
    island = next(z for z in cfg["no_go_zones"] if z["name"] == "kitchen-island")
    assert island["points"] == [[1.0, -3.0], [3.0, -2.0], [2.5, -1.0], [0.5, -2.0]]
    srv = build_server(policy_file=path)
    # Inside the island's bounding box but outside the tilted shape: allowed,
    # by a route that goes around it.
    for x, y in [(3.5, 0.0), (2.9, -2.9)]:
        res = call(srv, "move_to", {"x": x, "y": y})
        assert not res.get("isError"), res
    # The straight line back to the dock cuts across the island: refused.
    res = call(srv, "move_to", {"x": 0.0, "y": 0.0})
    assert res["isError"] is True
    assert "crosses collision zone 'kitchen-island'" in res["content"][0]["text"]
    # Inside the shape: refused, and the refusal names the corners.
    res = call(srv, "move_to", {"x": 1.8, "y": -2.0})
    assert res["isError"] is True
    text = res["content"][0]["text"]
    assert "kitchen-island" in text
    assert "polygon (1, -3), (3, -2), (2.5, -1), (0.5, -2)" in text


def test_l_shaped_flat_area_is_one_polygon_with_a_door_inside_it():
    path = POLICY_DIR / "l_shaped_flat.yaml"
    cfg = load_policy_file(path)
    assert cfg["max_speed"] == 0.4
    [flat] = cfg["allowed_areas"]
    assert flat["name"] == "flat"
    assert flat["points"] == [
        [-0.5, -1.0], [2.5, -1.0], [2.5, 0.0], [0.5, 0.0], [0.5, 2.0], [-0.5, 2.0],
    ]
    assert [z["name"] for z in cfg["no_go_zones"]] == ["balcony-door"]
    assert "points" in cfg["no_go_zones"][0]


def test_l_shaped_flat_refuses_the_inside_corner_and_the_space_beside_the_l():
    srv = build_server(policy_file=POLICY_DIR / "l_shaped_flat.yaml")
    # Along the hallway, then along the living room: both stay inside the L.
    for x, y in [(0.0, 1.5), (0.0, -0.5), (2.0, -0.5)]:
        res = call(srv, "move_to", {"x": x, "y": y})
        assert not res.get("isError"), res
    # Back to the hallway in one straight line cuts across the inside corner.
    res = call(srv, "move_to", {"x": 0.0, "y": 1.5})
    assert res["isError"] is True
    assert res["structuredContent"]["code"] == "allowed_area_path"
    assert "leaves the allowed areas at (1.5, 0)" in res["content"][0]["text"]
    # The empty corner of the bounding box is not part of the flat.
    res = call(srv, "move_to", {"x": 2.0, "y": 1.0})
    assert res["isError"] is True
    assert res["structuredContent"]["code"] == "outside_allowed_area"
    # The balcony door is refused by name.
    res = call(srv, "move_to", {"x": 2.4, "y": -0.5})
    assert res["isError"] is True
    assert res["structuredContent"]["code"] == "collision_zone"
    assert "balcony-door" in res["content"][0]["text"]


def test_l_shaped_flat_passes_mcp_selftest():
    args = Namespace(
        robot="mock://turtlebot4", policy=None, policy_file=None, max_speed=None,
        no_go=None, allow_area=None, confirm_moves=False, st_robot=None, st_policy=None,
        st_policy_file=str(POLICY_DIR / "l_shaped_flat.yaml"), st_max_speed=None,
        st_no_go=None, st_allow_area=None,
    )
    out, err = io.StringIO(), io.StringIO()
    assert mcp_selftest.main(args, stdout=out, stderr=err) == 0, out.getvalue()
    text = out.getvalue()
    assert "policy=l-shaped-flat" in text
    assert "PASS  no-go zone balcony-door" in text
    assert "PASS  move across the area's edge" in text
    assert "FAIL" not in text
