"""A policy file that writes a key twice is refused, not read in part.

YAML and JSON readers keep the last of two equal keys, so a second
``no_go_zones`` block dropped every zone of the first without a word.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from apyrobo.cli import main
from apyrobo.mcp_server import load_policy_file

TWO_BLOCKS = """\
max_speed: 0.5
no_go_zones:
  - {name: stairs, x_min: 2, y_min: 2, x_max: 4, y_max: 4}
no_go_zones:
  - {name: desk, x_min: 8, y_min: 8, x_max: 9, y_max: 9}
"""


def write(tmp_path, text, suffix=".yaml"):
    path = tmp_path / f"policy{suffix}"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (TWO_BLOCKS, "the file lists 'no_go_zones' twice"),
        ("max_speed: 0.2\nmax_speed: 2.0\n", "the file lists 'max_speed' twice"),
        ("max_speed: 0.2\n\"max_speed\": 2.0\n", "the file lists 'max_speed' twice"),
        (
            "no_go_zones:\n  - {x_min: 0, y_min: 0, x_max: 5, x_max: 1, y_max: 5}\n",
            r"no_go_zones\[0\] lists 'x_max' twice",
        ),
        ("places:\n  dock: [1, 2]\n  dock: [3, 4]\n", "places lists 'dock' twice"),
    ],
)
def test_yaml_key_written_twice_is_refused(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        load_policy_file(write(tmp_path, text))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('{"no_go_zones": ["2,2,4,4"], "no_go_zones": []}', "the file lists 'no_go_zones' twice"),
        (
            '{"allowed_areas": [{"x_min": 0, "y_min": 0, "x_max": 1, "x_max": 9, "y_max": 1}]}',
            r"allowed_areas\[0\] lists 'x_max' twice",
        ),
    ],
)
def test_json_key_written_twice_is_refused(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        load_policy_file(write(tmp_path, text, ".json"))


@pytest.mark.parametrize("command", [[], ["selftest"], ["config", "cursor"]])
def test_server_selftest_and_config_stop_with_the_message(tmp_path, capsys, monkeypatch, command):
    path = write(tmp_path, TWO_BLOCKS)
    monkeypatch.setattr("sys.argv", ["apyrobo", "mcp", "--policy-file", str(path), *command])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 1
    captured = capsys.readouterr()
    assert "'no_go_zones' twice" in captured.err + captured.out


def test_the_same_key_in_two_zones_is_fine(tmp_path):
    policy = load_policy_file(write(tmp_path, """\
no_go_zones:
  - {name: stairs, x_min: 2, y_min: 2, x_max: 4, y_max: 4}
  - {name: desk, x_min: 8, y_min: 8, x_max: 9, y_max: 9}
"""))
    assert [z["name"] for z in policy["no_go_zones"]] == ["stairs", "desk"]


def test_a_yaml_merge_may_override_a_key(tmp_path):
    policy = load_policy_file(write(tmp_path, """\
no_go_zones:
  - &a {x_min: 2, y_min: 2, x_max: 4, y_max: 4}
  - {<<: *a, x_max: 6}
"""))
    assert [z["x_max"] for z in policy["no_go_zones"]] == [4.0, 6.0]


def test_the_shipped_examples_still_load():
    files = sorted((Path(__file__).parent.parent / "examples" / "policies").glob("*.yaml"))
    assert files
    for path in files:
        load_policy_file(path)
