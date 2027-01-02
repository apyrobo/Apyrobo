"""
Robot — the primary interface for discovering and commanding robots.

This is the class that application code and AI agents use.  It hides
all ROS 2 details behind a clean, semantic API.

Usage (once a CapabilityAdapter is registered):

    robot = Robot.discover("gazebo://turtlebot4")
    caps  = robot.capabilities()
    robot.move(x=2.0, y=3.0, speed=0.5)
    robot.stop()
"""

from __future__ import annotations

import logging
from typing import Any

from apyrobo.core.adapters import (
    CapabilityAdapter,
    check_move_speed,
    check_move_target,
    check_rotate_command,
    get_adapter,
)
from apyrobo.core.schemas import AdapterState, RobotCapability

logger = logging.getLogger(__name__)


class Robot:
    """High-level robot handle returned by discovery."""

    def __init__(self, robot_id: str, adapter: CapabilityAdapter) -> None:
        self._robot_id = robot_id
        self._adapter = adapter
        self._capability: RobotCapability | None = None

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    @classmethod
    def discover(cls, uri: str, **kwargs: Any) -> "Robot":
        """
        Discover a robot from a URI.

        Supported URI schemes (extensible via adapters):
            ros2://               — any robot on the local ROS 2 network,
                                    including live Gazebo simulations
            mock://test           — in-memory mock for testing
            gazebo://turtlebot4   — physics-flavored mock (no Gazebo needed
                                    or used; see GazeboAdapter)

        Returns a Robot instance ready for .capabilities() and commands.
        """
        scheme, _, robot_name = uri.partition("://")
        if not robot_name:
            raise ValueError(f"Invalid robot URI: {uri!r}  (expected scheme://name, "
                             "e.g. mock://turtlebot4 or ros2://turtlebot4)")

        adapter = get_adapter(scheme, robot_name, **kwargs)
        # The adapter's name, because a vda5050:// URI can carry settings too.
        robot_id = getattr(adapter, "robot_name", robot_name)
        robot = cls(robot_id=robot_id, adapter=adapter)
        logger.info("Discovered robot %s via %s adapter", robot_id, scheme)
        return robot

    # ------------------------------------------------------------------
    # Capability query
    # ------------------------------------------------------------------

    def capabilities(self, refresh: bool = False) -> RobotCapability:
        """
        Return the semantic capability profile for this robot.

        Caches the result after the first call unless *refresh* is True.
        """
        if self._capability is None or refresh:
            self._capability = self._adapter.get_capabilities()
        return self._capability

    # ------------------------------------------------------------------
    # Commands — thin wrappers that delegate to the adapter
    # ------------------------------------------------------------------

    @property
    def default_speed(self) -> float | None:
        """Speed the adapter drives at when a move has no speed, if known."""
        return getattr(self._adapter, "default_speed", None)

    def move(self, x: float, y: float, speed: float | None = None) -> None:
        """Command the robot to move to (x, y) at optional *speed* m/s.

        *speed* None means the adapter's default. Zero, negative, NaN,
        infinite and non-number speeds raise ValueError before the adapter
        is called, whichever adapter it is. So do a NaN, infinite or
        non-number *x* or *y*.
        """
        check_move_target(x, y)
        check_move_speed(speed)
        self._adapter.move(x=x, y=y, speed=speed)

    def stop(self) -> None:
        """Immediately halt all motion — always works regardless of task state."""
        self._adapter.stop()

    def rotate(self, angle_rad: float, speed: float | None = None) -> None:
        """Rotate the robot in place by *angle_rad* radians.

        A NaN, infinite or non-number *angle_rad* or *speed* raises
        ValueError before the adapter is called, whichever adapter it is.

        Raises NotImplementedError, naming the adapter, when the adapter
        cannot turn in place (it keeps the base ``CapabilityAdapter.rotate``,
        which only logs a warning, as ros2:// and vda5050:// do). Nothing is
        sent, so the caller is not told a turn happened when it did not.
        """
        check_rotate_command(angle_rad, speed)
        if not self.can_rotate_in_place():
            name = type(self._adapter).__name__
            raise NotImplementedError(
                f"rotate is not available on this robot: {name} cannot turn in "
                "place, so nothing was sent and the robot did not move. Use move; "
                "the robot turns as it drives."
            )
        self._adapter.rotate(angle_rad=angle_rad, speed=speed)

    def can_rotate_in_place(self) -> bool:
        """False when the adapter keeps the base no-op rotate (ros2://, vda5050://)."""
        adapter = self._adapter
        if not isinstance(adapter, CapabilityAdapter):
            return True
        return getattr(type(adapter), "rotate", None) is not CapabilityAdapter.rotate

    def cancel(self) -> None:
        """Cancel the current navigation goal."""
        self._adapter.cancel()

    # ------------------------------------------------------------------
    # Gripper
    # ------------------------------------------------------------------

    def gripper_open(self) -> bool:
        """Open the gripper. Returns True on success."""
        return self._adapter.gripper_open()

    def gripper_close(self) -> bool:
        """Close the gripper. Returns True on success."""
        return self._adapter.gripper_close()

    # ------------------------------------------------------------------
    # State queries
    # ------------------------------------------------------------------

    @property
    def plans_own_path(self) -> bool:
        """True when the adapter's planner picks the route, not a straight line."""
        return getattr(self._adapter, "plans_own_path", False) is True

    def plan_path(self, x: float, y: float) -> list[tuple[float, float]]:
        """The route the adapter's planner would take to (x, y), without moving."""
        return self._adapter.plan_path(x, y)

    def get_position(self) -> tuple[float, float]:
        """Return the robot's current (x, y) position."""
        return self._adapter.get_position()

    def get_position_age(self) -> float | None:
        """Seconds since the robot last reported its position, or None if the
        adapter cannot tell."""
        age = getattr(self._adapter, "get_position_age", None)
        return age() if callable(age) else None

    def get_orientation(self) -> float:
        """Return the robot's current heading in radians."""
        return self._adapter.get_orientation()

    def get_health(self) -> dict[str, Any]:
        """Return a health/status dict."""
        return self._adapter.get_health()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def connect(self) -> None:
        """Establish connection to the robot/platform."""
        self._adapter.connect()

    def disconnect(self) -> None:
        """Cleanly disconnect from the robot/platform."""
        self._adapter.disconnect()

    @property
    def health(self) -> Any:
        """Connection health monitor, if available (ros2:// adapter only)."""
        return getattr(self._adapter, "health", None)

    @property
    def is_connected(self) -> bool:
        """Whether the adapter has an active connection."""
        return self._adapter.is_connected

    @property
    def state(self) -> AdapterState:
        """Current adapter state."""
        return self._adapter.state

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    @property
    def robot_id(self) -> str:
        return self._robot_id

    def __repr__(self) -> str:
        return f"<Robot id={self._robot_id!r} adapter={type(self._adapter).__name__}>"
