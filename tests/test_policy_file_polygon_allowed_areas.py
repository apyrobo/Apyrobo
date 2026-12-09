"""Polygon allowed areas in `apyrobo mcp --policy-file`, and what selftest does with them."""

from __future__ import annotations

import io
from argparse import Namespace

import pytest

from apyrobo import mcp_selftest
from apyrobo.mcp_server import build_server, load_policy_file

# An L-shaped flat: the corner (5, 5) is outside it.
L_FLAT = """\
name: flat
allowed_areas:
  - name: flat
    points: [[0, 0], [8, 0], [8, 3], [3, 3], [3, 7], [0, 7]]
"""


def call(server, name, arguments=None):
    resp = server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": name, "arguments": arguments or {}},
    })
    return resp["result"]


def position(server):
    status = server.toolbox.robot.get_position()
    return tuple(round(v, 6) for v in status)


@pytest.fixture
def l_flat(tmp_path):
    p = tmp_path / "flat.yaml"
    p.write_text(L_FLAT)
    return p


def test_l_shaped_area_loads_as_a_polygon(l_flat):
    cfg = load_policy_file(l_flat)
    assert cfg["allowed_areas"] == [{
        "name": "flat",
        "points": [[0.0, 0.0], [8.0, 0.0], [8.0, 3.0], [3.0, 3.0], [3.0, 7.0], [0.0, 7.0]],
    }]


def test_target_in_the_missing_corner_is_refused(l_flat):
    srv = build_server(policy_file=l_flat)
    res = call(srv, "move_to", {"x": 1.0, "y": 1.0})
    assert not res.get("isError"), res
    res = call(srv, "move_to", {"x": 5.0, "y": 5.0})
    assert res["isError"] is True
    assert "outside every allowed area" in res["content"][0]["text"]
    assert position(srv) == (1.0, 1.0)


def test_move_across_the_inside_corner_is_refused(l_flat):
    srv = build_server(policy_file=l_flat)
    for x, y in [(1.0, 1.0), (7.0, 1.0)]:
        res = call(srv, "move_to", {"x": x, "y": y})
        assert not res.get("isError"), res
    # Both ends are in the flat; the straight line cuts through (5, 4).
    res = call(srv, "move_to", {"x": 1.0, "y": 6.0})
    assert res["isError"] is True
    assert "leaves the allowed areas" in res["content"][0]["text"]
    assert position(srv) == (7.0, 1.0)
    # Round the corner in two moves that each stay inside.
    for x, y in [(1.0, 1.0), (1.0, 6.0)]:
        res = call(srv, "move_to", {"x": x, "y": y})
        assert not res.get("isError"), res


def test_self_crossing_area_is_refused_at_load(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("allowed_areas:\n  - {name: bow, points: [[0, 0], [2, 2], [2, 0], [0, 2]]}\n")
    with pytest.raises(ValueError, match=r"allowed_areas\[0\]") as err:
        load_policy_file(p)
    assert "edges cross" in str(err.value)
    with pytest.raises(ValueError, match="edges cross"):
        build_server(policy_file=p)


def test_robot_status_lists_the_polygon_area(l_flat):
    srv = build_server(policy_file=l_flat)
    areas = srv.toolbox.enforcer.policy.allowed_areas
    assert areas[0]["points"][1] == [8.0, 0.0]


def _selftest(path):
    args = Namespace(
        robot="mock://turtlebot4", policy=None, policy_file=None, max_speed=None,
        no_go=None, allow_area=None, confirm_moves=False, st_robot=None, st_policy=None,
        st_policy_file=str(path), st_max_speed=None, st_no_go=None, st_allow_area=None,
    )
    out, err = io.StringIO(), io.StringIO()
    code = mcp_selftest.main(args, stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def test_selftest_tries_a_move_across_the_inside_corner(l_flat):
    code, out, err = _selftest(l_flat)
    assert code == 0, out + err
    assert "PASS  move outside the allowed areas" in out
    assert "PASS  move across the area's edge: move" in out
    assert "refused, robot stayed put" in out
    assert "not tried" not in out


def test_selftest_targets_stay_inside_a_far_away_l(tmp_path):
    p = tmp_path / "far.yaml"
    p.write_text(
        "allowed_areas:\n"
        "  - {name: far, points: [[10, 10], [14, 10], [14, 11], [11, 11], [11, 14], [10, 14]]}\n"
    )
    code, out, _ = _selftest(p)
    assert code == 0, out
    assert "PASS  normal move" in out
    assert "PASS  move across the area's edge: move" in out


def test_convex_polygon_area_has_no_such_move_to_try(tmp_path):
    p = tmp_path / "tri.yaml"
    p.write_text("allowed_areas:\n  - {points: [[-2, -2], [6, -2], [-2, 6]]}\n")
    code, out, _ = _selftest(p)
    assert code == 0, out
    assert "PASS  move across the area's edge: not tried" in out


def test_selftest_fails_when_the_server_lets_the_corner_move_through(l_flat, monkeypatch):
    real = mcp_selftest._Client.tool

    def lenient(self, name, **arguments):
        result = real(self, name, **arguments)
        # Once the robot is in place, drop the areas so the next move runs.
        self._server.toolbox.enforcer.policy.allowed_areas = []
        return result

    monkeypatch.setattr(mcp_selftest._Client, "tool", lenient)
    code, out, _ = _selftest(l_flat)
    assert code == 1
    assert "FAIL" in out
