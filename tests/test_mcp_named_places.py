"""``places`` in a policy file: names the agent can read, checked at start."""

from __future__ import annotations

import io
import json
from argparse import Namespace
from pathlib import Path

import pytest

from apyrobo import mcp_selftest
from apyrobo.mcp_server import build_server, load_policy_file

EXAMPLE = Path(__file__).resolve().parent.parent / "examples/policies/home_known_spots.yaml"


def write(tmp_path, text, name="policy.yaml"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def call(server, name, **arguments):
    return server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    })["result"]


def status(server):
    return json.loads(call(server, "robot_status")["content"][0]["text"])


def selftest(path):
    out, err = io.StringIO(), io.StringIO()
    code = mcp_selftest.main(Namespace(st_policy_file=str(path)), stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def test_status_and_instructions_list_the_places(tmp_path):
    path = write(tmp_path, "places: {Kitchen: [4.0, 1.5], ' dock  3 ': [5, -1]}\n")
    server = build_server(policy_file=path)
    assert status(server)["places"] == {
        "Kitchen": {"x": 4.0, "y": 1.5}, "dock 3": {"x": 5.0, "y": -1.0},
    }
    assert "Kitchen (4, 1.5), dock 3 (5, -1)." in server.instructions()


def test_a_json_file_names_places_too(tmp_path):
    path = write(tmp_path, '{"places": {"dock": [0, 0]}}', "policy.json")
    assert load_policy_file(path)["places"] == {"dock": (0.0, 0.0)}


@pytest.mark.parametrize("text", ["max_speed: 0.5\n", "places:\n", "places: {}\n"])
def test_without_places_nothing_changes(tmp_path, text):
    server = build_server(policy_file=write(tmp_path, text))
    assert "places" not in status(server)
    assert "laces" not in server.instructions()


def test_a_long_list_is_cut_in_the_instructions_only(tmp_path):
    path = write(tmp_path, json.dumps({"places": {f"p{i}": [i, 0] for i in range(12)}}))
    server = build_server(policy_file=path)
    assert "p9 (9, 0), and 2 more in robot_status." in server.instructions()
    assert len(status(server)["places"]) == 12


@pytest.mark.parametrize("text, message", [
    ("places: [kitchen]\n", "must map names"),
    ("places: {3: [1, 2]}\n", "put it in quotes"),
    ("places: {' ': [1, 2]}\n", "must not be empty"),
    ("places: {dock: [1]}\n", "two finite numbers"),
    ("places: {dock: [1, 2, 3]}\n", "two finite numbers"),
    ("places: {dock: '1,2'}\n", "two finite numbers"),
    ("places: {dock: [1, .nan]}\n", "two finite numbers"),
    ("places: {dock: [.inf, 1]}\n", "two finite numbers"),
    ("places: {dock: [true, 1]}\n", "two finite numbers"),
    (f"places: {{dock: [1{'0' * 400}, 1]}}\n", "two finite numbers"),
    ("places: {Dock 3: [1, 2], 'dock  3': [3, 4]}\n", "are the same name"),
    ("places:\n  dock: [1, 2]\n  dock: [3, 4]\n", "'dock' twice"),
])
def test_a_bad_place_stops_the_start(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        build_server(policy_file=write(tmp_path, text))


def test_a_place_written_twice_in_json_is_refused(tmp_path):
    path = write(tmp_path, '{"places": {"dock": [1, 2], "dock": [3, 4]}}', "policy.json")
    with pytest.raises(ValueError, match="'dock' twice"):
        load_policy_file(path)


def test_a_place_gives_no_way_past_a_zone(tmp_path):
    path = write(tmp_path, "places: {vault: [3, 3]}\nno_go_zones: ['2,2,4,4']\n")
    server = build_server(policy_file=path)
    result = call(server, "move_to", x=3, y=3)
    assert result["isError"] is True
    assert status(server)["position"] == {"x": 0.0, "y": 0.0}


def test_planning_by_name_is_still_refused(tmp_path):
    server = build_server(policy_file=write(tmp_path, "places: {kitchen: [4, 1.5]}\n"))
    result = call(server, "execute_task", task="go to the kitchen")
    assert result["isError"] is True
    assert "no coordinates" in result["content"][0]["text"]


def test_selftest_warns_about_places_out_of_reach(tmp_path):
    path = write(tmp_path, (
        "places: {vault: [3, 3], yard: [50, 0], sofa: [1, 1]}\n"
        "no_go_zones: [{name: safe, x_min: 2, y_min: 2, x_max: 4, y_max: 4}]\n"
        "allowed_areas: ['-5,-5,10,10']\n"
    ))
    code, out, err = selftest(path)
    assert code == 0, out + err
    assert "warn  place vault (3, 3) is inside no-go zone safe" in out
    assert "warn  place yard (50, 0) is outside every allowed area" in out
    assert "place sofa" not in out


def test_the_example_names_places_the_robot_may_drive_to():
    places = load_policy_file(EXAMPLE)["places"]
    assert set(places) == {"dock", "sofa", "kitchen"}
    server = build_server(policy_file=EXAMPLE)
    for x, y in places.values():
        result = call(server, "move_to", x=x, y=y)
        assert not result.get("isError"), result
    code, out, _ = selftest(EXAMPLE)
    assert code == 0
    assert "warn  place" not in out
