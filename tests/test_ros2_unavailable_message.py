"""The error for ros2:// without ROS 2 tells a ROS user what to do."""

from __future__ import annotations

import pytest

from apyrobo.core.adapters import _ADAPTER_REGISTRY


def _message() -> str:
    adapter = _ADAPTER_REGISTRY["ros2"]
    if adapter.__name__ != "_ROS2Unavailable":
        pytest.skip("ROS 2 is importable here, so the stub is not installed")
    with pytest.raises(RuntimeError) as err:
        adapter("turtlebot4")
    return str(err.value)


def test_says_to_source_ros_first():
    assert "source /opt/ros/<distro>/setup.bash" in _message()


def test_does_not_send_users_to_a_container_without_ros2():
    # The apyrobo-api image is plain Python and docker-compose.yml has no
    # "apyrobo" service, so the old "docker compose ... exec apyrobo bash"
    # line led nowhere. Point at running next to ROS 2 instead.
    message = _message()
    assert "only available" not in message
    assert "docker compose" not in message
    assert "ROS_DOMAIN_ID" in message
    assert "docs/first-real-robot.md" in message


def test_points_at_the_docs_and_keeps_the_import_cause():
    message = _message()
    assert "docs/mcp.md" in message
    assert "import failed:" in message


def test_does_not_offer_the_gazebo_mock_as_a_simulation():
    # gazebo:// is a physics-flavoured mock (GazeboAdapter warns that it
    # does not connect to Gazebo), so "gazebo:// for sim" sent a user who
    # wanted a simulation to something that is not one.
    message = _message()
    assert "gazebo:// for sim" not in message
    assert "does not connect to Gazebo" in message
    assert "docs/QUICKSTART.md (Simulated Nav2 in Gazebo)" in message


def test_the_simulation_it_names_is_in_the_quickstart():
    from pathlib import Path

    quickstart = Path(__file__).resolve().parents[1] / "docs" / "QUICKSTART.md"
    assert "## Simulated Nav2 in Gazebo" in quickstart.read_text(encoding="utf-8")
    assert "demo container drives the robot over ros2://" in _message()


def test_gazebo_adapter_still_says_it_is_a_mock(caplog, monkeypatch):
    # The message leans on this: gazebo:// itself says it is not Gazebo.
    # It says so once per process, so clear that flag for this test.
    from apyrobo.core.adapters import GazeboAdapter

    monkeypatch.setattr(GazeboAdapter, "_stand_in_warned", False)
    with caplog.at_level("WARNING", logger="apyrobo.core.adapters"):
        GazeboAdapter("turtlebot3")
    assert "does not connect to Gazebo" in caplog.text
