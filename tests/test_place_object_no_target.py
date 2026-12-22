"""place_object puts the object down where the robot is, so a plan shows no target.

It used to carry target_x=0, target_y=0 that nothing read: plan_task for
"deliver the package to dock 3" showed the drop-off at dock 3 and then a
place step at (0, 0), which a model or a person reading the plan would take
for a second destination.
"""

from __future__ import annotations

import json
from pathlib import Path

from apyrobo.mcp_server import build_server
from apyrobo.skills.skill import BUILTIN_SKILLS

ROOT = Path(__file__).resolve().parent.parent


def test_builtin_place_object_has_no_target():
    assert BUILTIN_SKILLS["place_object"].parameters == {}


def test_skill_package_json_matches():
    spec = json.loads(
        (ROOT / "skills/builtin-skills/skills/place_object.json").read_text(encoding="utf-8")
    )
    assert spec["parameters"] == {}
    assert spec["description"] == BUILTIN_SKILLS["place_object"].description


def test_delivery_plan_places_where_it_drove(tmp_path):
    policy = tmp_path / "policy.yaml"
    policy.write_text("places:\n  dock 3: [5.0, 1.0]\n", encoding="utf-8")
    server = build_server(policy_file=policy)
    reply = server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "plan_task", "arguments": {"task": "deliver the package to dock 3"}},
    })["result"]
    steps = json.loads(reply["content"][0]["text"])["steps"]
    assert [s["skill_id"].rsplit("_", 1)[0] for s in steps] == [
        "navigate_to", "pick_object", "navigate_to", "place_object",
    ]
    assert (steps[2]["parameters"]["x"], steps[2]["parameters"]["y"]) == (5.0, 1.0)
    assert steps[3]["parameters"] == {}
