"""Tests for Nav2 navigation adapter."""
from __future__ import annotations

import asyncio
import pytest

from apyrobo.nav2 import (
    Nav2Config,
    NavigationGoal,
    NavigationResult,
    Nav2Adapter,
    MockNav2Adapter,
)


# ---------------------------------------------------------------------------
# MockNav2Adapter
# ---------------------------------------------------------------------------

class TestMockNav2Adapter:
    def test_connect_sets_connected(self):
        adapter = MockNav2Adapter()
        asyncio.run(adapter.connect())
        assert adapter._connected is True

    def test_disconnect_clears_connected(self):
        adapter = MockNav2Adapter()
        asyncio.run(adapter.connect())
        asyncio.run(adapter.disconnect())
        assert adapter._connected is False

    def test_navigate_to_returns_success(self):
        adapter = MockNav2Adapter()
        asyncio.run(adapter.connect())
        goal = NavigationGoal(x=1.0, y=2.0)
        result = asyncio.run(adapter.navigate_to(goal))
        assert isinstance(result, NavigationResult)
        assert result.success is True

    def test_navigate_to_updates_pose(self):
        adapter = MockNav2Adapter()
        asyncio.run(adapter.connect())
        goal = NavigationGoal(x=3.5, y=-1.0, yaw=1.57)
        asyncio.run(adapter.navigate_to(goal))
        pose = adapter.get_current_pose()
        assert pose["x"] == pytest.approx(3.5)
        assert pose["y"] == pytest.approx(-1.0)

    def test_cancel_navigation(self):
        adapter = MockNav2Adapter()
        asyncio.run(adapter.connect())
        asyncio.run(adapter.cancel_navigation())
        assert adapter.is_navigating() is False

    def test_get_current_pose_returns_dict(self):
        adapter = MockNav2Adapter()
        pose = adapter.get_current_pose()
        assert isinstance(pose, dict)
        assert "x" in pose
        assert "y" in pose
        assert "yaw" in pose

    def test_is_navigating_false_after_complete(self):
        adapter = MockNav2Adapter()
        asyncio.run(adapter.connect())
        goal = NavigationGoal(x=0.0, y=0.0)
        asyncio.run(adapter.navigate_to(goal))
        assert adapter.is_navigating() is False

    def test_navigate_not_connected_fails(self):
        adapter = MockNav2Adapter()
        goal = NavigationGoal(x=1.0, y=1.0)
        result = asyncio.run(adapter.navigate_to(goal))
        assert result.success is False

    def test_set_initial_pose(self):
        adapter = MockNav2Adapter()
        adapter.set_initial_pose(1.0, 2.0, 0.5)
        pose = adapter.get_current_pose()
        assert pose["x"] == pytest.approx(1.0)
        assert pose["y"] == pytest.approx(2.0)
        assert pose["yaw"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# NavigationGoal dataclass
# ---------------------------------------------------------------------------

class TestNavigationGoal:
    def test_required_fields(self):
        goal = NavigationGoal(x=1.0, y=2.0)
        assert goal.x == 1.0
        assert goal.y == 2.0

    def test_optional_defaults(self):
        goal = NavigationGoal(x=0.0, y=0.0)
        assert goal.z == 0.0
        assert goal.yaw == 0.0
        assert goal.frame_id == "map"

    def test_custom_frame(self):
        goal = NavigationGoal(x=1.0, y=1.0, frame_id="odom")
        assert goal.frame_id == "odom"


# ---------------------------------------------------------------------------
# Nav2Adapter stub mode (rclpy not available)
# ---------------------------------------------------------------------------

class TestNav2AdapterStubMode:
    def test_stub_mode_when_rclpy_unavailable(self):
        import apyrobo.nav2 as nav2_mod
        original = nav2_mod._RCLPY_AVAILABLE
        nav2_mod._RCLPY_AVAILABLE = False
        try:
            adapter = Nav2Adapter()
            assert adapter._stub_mode is True
        finally:
            nav2_mod._RCLPY_AVAILABLE = original

    def test_stub_connect_succeeds(self):
        adapter = MockNav2Adapter()
        asyncio.run(adapter.connect())
        assert adapter._connected is True

    def test_stub_navigate_returns_success(self):
        adapter = MockNav2Adapter()
        asyncio.run(adapter.connect())
        result = asyncio.run(
            adapter.navigate_to(NavigationGoal(x=0.5, y=0.5))
        )
        assert result.success is True
        assert result.elapsed_s >= 0.0


# ---------------------------------------------------------------------------
# New spec-required methods
# ---------------------------------------------------------------------------

class TestNavigateToXY:
    def test_navigate_to_xy_success(self):
        adapter = MockNav2Adapter()
        asyncio.run(adapter.connect())
        result = asyncio.run(
            adapter.navigate_to_xy(1.0, 2.0)
        )
        assert result.success is True

    def test_navigate_to_xy_updates_pose(self):
        adapter = MockNav2Adapter()
        asyncio.run(adapter.connect())
        asyncio.run(adapter.navigate_to_xy(3.0, 4.0, theta=1.0))
        pose = adapter.get_current_pose()
        assert pose["x"] == pytest.approx(3.0)
        assert pose["y"] == pytest.approx(4.0)

    def test_navigate_to_xy_theta_stored(self):
        adapter = MockNav2Adapter()
        asyncio.run(adapter.connect())
        asyncio.run(adapter.navigate_to_xy(0.0, 0.0, theta=1.57))
        pose = adapter.get_current_pose()
        assert pose["yaw"] == pytest.approx(1.57)


class TestFollowWaypoints:
    def test_follow_empty_waypoints(self):
        adapter = MockNav2Adapter()
        asyncio.run(adapter.connect())
        results = asyncio.run(
            adapter.follow_waypoints([])
        )
        assert results == []

    def test_follow_single_waypoint_success(self):
        adapter = MockNav2Adapter()
        asyncio.run(adapter.connect())
        results = asyncio.run(
            adapter.follow_waypoints([{"x": 1.0, "y": 2.0}])
        )
        assert len(results) == 1
        assert results[0].success is True

    def test_follow_multiple_waypoints(self):
        adapter = MockNav2Adapter()
        asyncio.run(adapter.connect())
        wps = [{"x": 1.0, "y": 0.0}, {"x": 2.0, "y": 0.0}, {"x": 3.0, "y": 0.0}]
        results = asyncio.run(
            adapter.follow_waypoints(wps)
        )
        assert len(results) == 3
        assert all(r.success for r in results)

    def test_follow_waypoints_with_theta(self):
        adapter = MockNav2Adapter()
        asyncio.run(adapter.connect())
        results = asyncio.run(
            adapter.follow_waypoints([{"x": 1.0, "y": 1.0, "theta": 0.5}])
        )
        assert results[0].success is True

    def test_follow_waypoints_pose_updates_to_last(self):
        adapter = MockNav2Adapter()
        asyncio.run(adapter.connect())
        asyncio.run(
            adapter.follow_waypoints([{"x": 1.0, "y": 0.0}, {"x": 5.0, "y": 0.0}])
        )
        pose = adapter.get_current_pose()
        assert pose["x"] == pytest.approx(5.0)


class TestGetCostmap:
    def test_get_costmap_returns_dict(self):
        adapter = MockNav2Adapter()
        assert isinstance(adapter.get_costmap(), dict)

    def test_get_costmap_empty_without_checker(self):
        adapter = MockNav2Adapter()
        assert adapter.get_costmap() == {}


class TestGetNavigationStatus:
    def test_status_idle_when_not_navigating(self):
        adapter = MockNav2Adapter()
        assert adapter.get_navigation_status() == "idle"

    def test_status_navigating_while_navigating(self):
        adapter = MockNav2Adapter()
        adapter._navigating = True
        assert adapter.get_navigation_status() == "navigating"

    def test_status_idle_after_navigation_complete(self):
        adapter = MockNav2Adapter()
        asyncio.run(adapter.connect())
        asyncio.run(
            adapter.navigate_to(NavigationGoal(x=1.0, y=0.0))
        )
        assert adapter.get_navigation_status() == "idle"


# ---------------------------------------------------------------------------
# Nav2Adapter with rclpy installed but the connect failing: fail closed
# ---------------------------------------------------------------------------

class _FailingRclpy:
    """rclpy stand-in: imports fine, node creation raises."""

    def ok(self):
        return True

    def init(self):
        pass

    def create_node(self, name):
        raise RuntimeError("no ROS 2 graph reachable")

    def shutdown(self):
        pass


class TestNav2AdapterConnectFailure:
    @pytest.fixture
    def adapter(self, monkeypatch):
        import apyrobo.nav2 as nav2_mod
        monkeypatch.setattr(nav2_mod, "_RCLPY_AVAILABLE", True)
        monkeypatch.setattr(nav2_mod, "rclpy", _FailingRclpy())
        return Nav2Adapter()

    def test_connect_raises_with_reason(self, adapter):
        with pytest.raises(ConnectionError) as info:
            asyncio.run(adapter.connect())
        msg = str(info.value)
        assert "no ROS 2 graph reachable" in msg
        assert "ROS_DOMAIN_ID" in msg
        assert "Nav2 is running" in msg

    def test_failed_connect_does_not_fall_back_to_stub(self, adapter):
        with pytest.raises(ConnectionError):
            asyncio.run(adapter.connect())
        assert adapter._connected is False
        assert adapter._stub_mode is False

    def test_navigate_after_failed_connect_reports_failure(self, adapter):
        with pytest.raises(ConnectionError):
            asyncio.run(adapter.connect())
        result = asyncio.run(adapter.navigate_to(NavigationGoal(x=1.0, y=2.0)))
        assert result.success is False
        assert "Nav2 connect failed" in result.message
        assert "no ROS 2 graph reachable" in result.message
        assert adapter.get_current_pose() == {"x": 0.0, "y": 0.0, "yaw": 0.0}

    def test_navigate_without_connect_still_says_not_connected(self, adapter):
        result = asyncio.run(adapter.navigate_to(NavigationGoal(x=1.0, y=2.0)))
        assert result.success is False
        assert result.message == "not connected"
