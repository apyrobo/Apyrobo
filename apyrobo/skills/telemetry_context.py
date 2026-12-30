"""Live telemetry context injection for LLM-based planning.

``TelemetryContextProvider`` samples a connected robot's current state
(position, battery, errors) and formats it as a compact context string that is
added to the LLM's planning prompt on every call, so the planner can use it
without making explicit tool calls.

A ``Robot`` gives its position, and its battery level and number of errors when
the adapter's ``get_health()`` reports them (``ros2://`` does not). What is not
reported is left out of the block. Velocity and sensor status appear only for a
robot object of your own with ``get_velocity()`` or ``get_sensor_status()``.

``ros2://`` keeps giving the last position when odometry stops. When the last
report was already more than 3 s old as the position was read, the block says so:
``Position: x=1.00, y=2.00 (may be old, last reported 42s ago)``. On ``ros2://``
only odometry counts as a report, not Nav2's feedback. Other adapters do not tell
how old their position is, so nothing is added for them.

Usage::

    from apyrobo.skills.telemetry_context import TelemetryContextProvider
    from apyrobo.skills.agent import Agent
    from apyrobo.core.robot import Robot
    from apyrobo.llm_models import DEFAULT_ANTHROPIC_FAST_MODEL

    robot = Robot.discover("mock://turtlebot4")
    telemetry = TelemetryContextProvider(robot, refresh_interval=5.0)

    agent = Agent(provider="llm", model=DEFAULT_ANTHROPIC_FAST_MODEL,
                  telemetry_provider=telemetry)

    graph = agent.plan("navigate to the charging dock", robot)
    # The LLM prompt now includes:
    # [Robot State — sampled 0.1s ago]
    # Position: x=0.00, y=0.00
    # Battery:  100%
"""
from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

# A position older than this when it was read is marked as old in the block.
_OLD_POSITION_S = 3.0


class TelemetrySnapshot:
    """One point-in-time sample of robot sensor data."""

    __slots__ = (
        "timestamp",
        "position",
        "heading_deg",
        "battery_pct",
        "linear_velocity",
        "angular_velocity",
        "sensor_status",
        "active_errors",
        "position_age",
    )

    def __init__(
        self,
        timestamp: float,
        position: tuple[float, float] | None = None,
        heading_deg: float | None = None,
        battery_pct: float | None = None,
        linear_velocity: float | None = None,
        angular_velocity: float | None = None,
        sensor_status: dict[str, str] | None = None,
        active_errors: list[str] | None = None,
        position_age: float | None = None,
    ) -> None:
        self.timestamp = timestamp
        self.position = position
        self.heading_deg = heading_deg
        self.battery_pct = battery_pct
        self.linear_velocity = linear_velocity
        self.angular_velocity = angular_velocity
        self.sensor_status = sensor_status or {}
        self.active_errors = active_errors or []
        # How old the position was at ``timestamp``; None if the robot cannot tell.
        self.position_age = position_age

    def age_seconds(self) -> float:
        return time.monotonic() - self.timestamp

    def to_context_string(self) -> str:
        """Format as a compact LLM-readable context block."""
        age = self.age_seconds()
        lines = [f"[Robot State — sampled {age:.1f}s ago]"]

        if self.position is not None:
            pos_str = f"x={self.position[0]:.2f}, y={self.position[1]:.2f}"
            heading_str = f"  Heading: {self.heading_deg:.0f}°" if self.heading_deg is not None else ""
            old_str = ""
            if self.position_age is not None and self.position_age > _OLD_POSITION_S:
                old_str = f" (may be old, last reported {self.position_age + age:.0f}s ago)"
            lines.append(f"Position: {pos_str}{heading_str}{old_str}")

        if self.battery_pct is not None:
            lines.append(f"Battery:  {self.battery_pct:.0f}%")

        if self.linear_velocity is not None or self.angular_velocity is not None:
            lin = f"linear={self.linear_velocity:.2f} m/s" if self.linear_velocity is not None else ""
            ang = f"angular={self.angular_velocity:.2f} rad/s" if self.angular_velocity is not None else ""
            vel_parts = [p for p in (lin, ang) if p]
            if vel_parts:
                lines.append(f"Velocity: {', '.join(vel_parts)}")

        if self.sensor_status:
            sensor_str = ", ".join(
                f"{name} {'OK' if status == 'ok' else status}"
                for name, status in self.sensor_status.items()
            )
            lines.append(f"Sensors:  {sensor_str}")

        if self.active_errors:
            lines.append(f"Errors:   {'; '.join(self.active_errors)}")

        return "\n".join(lines)


class TelemetryContextProvider:
    """Samples live robot state and injects it into LLM planning prompts.

    Spawns a background thread that polls the robot at ``refresh_interval``
    seconds. The most recent snapshot is thread-safe to read.

    Parameters
    ----------
    robot:
        A connected ``Robot`` instance, or any object with some of
        ``get_position()``, ``get_position_age()``, ``get_health()``,
        ``get_battery_level()``, ``get_velocity()``, ``get_sensor_status()`` and
        ``get_active_errors()``; missing methods are skipped.
    refresh_interval:
        How often to poll the robot in seconds (default: 5.0).
    max_snapshot_age:
        If the snapshot is older than this, return a stale-data warning in the
        context string instead of silently using old data (default: 30.0).
    """

    def __init__(
        self,
        robot: Any,
        refresh_interval: float = 5.0,
        max_snapshot_age: float = 30.0,
    ) -> None:
        self._robot = robot
        self._refresh_interval = refresh_interval
        self._max_snapshot_age = max_snapshot_age
        self._snapshot: TelemetrySnapshot | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_background_poll()

    # ------------------------------------------------------------------
    # Background polling
    # ------------------------------------------------------------------

    def _start_background_poll(self) -> None:
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                snap = self._sample()
                with self._lock:
                    self._snapshot = snap
            except Exception as exc:
                logger.debug("TelemetryContextProvider poll error: %s", exc)
            self._stop_event.wait(self._refresh_interval)

    def _sample(self) -> TelemetrySnapshot:
        """Pull current state from the robot. Missing methods are skipped."""
        pos: tuple[float, float] | None = None
        heading: float | None = None
        battery: float | None = None
        lin_vel: float | None = None
        ang_vel: float | None = None
        sensors: dict[str, str] = {}
        errors: list[str] = []
        pos_age: float | None = None

        # Asked before the position, so a new report in between cannot make an
        # old position look fresh.
        try:
            raw_age = self._robot.get_position_age()
            if raw_age is not None and math.isfinite(float(raw_age)):
                pos_age = float(raw_age)
        except Exception:
            pass

        try:
            raw_pos = self._robot.get_position()
            if raw_pos is not None:
                pos = (float(raw_pos[0]), float(raw_pos[1]))
                if len(raw_pos) > 2:
                    heading = math.degrees(float(raw_pos[2])) % 360
        except Exception:
            pass

        # Robot reports its battery and error count here, and nowhere else.
        health: dict[str, Any] = {}
        try:
            raw_health = self._robot.get_health()
            if isinstance(raw_health, dict):
                health = raw_health
        except Exception:
            pass

        try:
            if hasattr(self._robot, "get_battery_level"):
                batt = self._robot.get_battery_level()
                if batt is not None:
                    battery = float(batt) * 100 if float(batt) <= 1.0 else float(batt)
            elif health.get("battery_pct") is not None:
                battery = float(health["battery_pct"])  # percent, not a fraction
            if battery is not None and not math.isfinite(battery):
                battery = None
        except Exception:
            pass

        try:
            vel = self._robot.get_velocity()
            if vel is not None:
                lin_vel = float(vel[0]) if hasattr(vel, "__getitem__") else float(vel)
                ang_vel = float(vel[1]) if hasattr(vel, "__getitem__") and len(vel) > 1 else None
        except Exception:
            pass

        try:
            sensor_data = self._robot.get_sensor_status()
            if isinstance(sensor_data, dict):
                sensors = {k: str(v) for k, v in sensor_data.items()}
        except Exception:
            pass

        try:
            if hasattr(self._robot, "get_active_errors"):
                errs = self._robot.get_active_errors()
                if errs:
                    errors = [str(e) for e in errs]
            elif int(health.get("errors") or 0) > 0:
                errors = [f"{int(health['errors'])} reported by the robot"]
        except Exception:
            pass

        return TelemetrySnapshot(
            timestamp=time.monotonic(),
            position=pos,
            heading_deg=heading,
            battery_pct=battery,
            linear_velocity=lin_vel,
            angular_velocity=ang_vel,
            sensor_status=sensors,
            active_errors=errors,
            position_age=pos_age,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_snapshot(self) -> TelemetrySnapshot | None:
        with self._lock:
            return self._snapshot

    def get_context_string(self) -> str:
        """Return the current telemetry as an LLM context string.

        Returns an empty string if no data has been sampled yet.
        Returns a stale-data warning if the snapshot is older than
        ``max_snapshot_age`` seconds.
        """
        with self._lock:
            snap = self._snapshot

        if snap is None:
            return ""

        if snap.age_seconds() > self._max_snapshot_age:
            return (
                f"[Robot State — WARNING: data is {snap.age_seconds():.0f}s old, "
                "may not reflect current state]"
            )

        return snap.to_context_string()

    def stop(self) -> None:
        """Stop the background polling thread."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def __del__(self) -> None:
        try:
            self.stop()
        except Exception:
            pass
