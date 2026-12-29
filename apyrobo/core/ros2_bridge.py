"""
ROS 2 Bridge Adapter — production-grade connection to real ROS 2 robots.

This adapter translates APYROBO's semantic commands into:
    - Nav2 NavigateToPose action goals (proper goal-based navigation)
    - cmd_vel Twist fallback for simple moves
    - Odometry subscription for continuous pose tracking
    - Topic introspection for auto capability discovery

Requires rclpy, nav2_msgs and tf_transformations from a sourced ROS 2
install (Humble or Jazzy). The images in docker/ that bundle ROS 2 are for
CI and the Gazebo demos; the apyrobo-api image does not include it.

Usage:
    robot = Robot.discover("ros2://turtlebot4")     # real robot OR live Gazebo sim
    # Note: gazebo:// is NOT this adapter — it is a physics-flavored mock
    # (see core/adapters.py). A live Gazebo sim is driven via ros2://.

Node lifecycle: all ros2:// adapters in a process share one rclpy node
("apyrobo_bridge") spun by a daemon thread, so it dies with the process.
Long-running hosts that want the DDS participant removed from the graph
promptly (rather than after lease timeout) should call
``_ROS2NodeManager.shutdown()`` when done with all robots. This is not
wired to ``atexit`` on purpose: teardown ordering against a still-spinning
executor at interpreter exit is unreliable.

Architecture:
    APYROBO Agent
        │
        ▼
    ROS2Adapter.move(x, y, speed)
        │
        ├──► Nav2 NavigateToPose action (preferred)
        │       └── goal tracking, feedback, timeout, cancel
        │
        └──► cmd_vel Twist (fallback if Nav2 unavailable)
                └── proportional controller loop
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import subprocess
import threading
import time
from enum import Enum
from typing import Any

from apyrobo.core.adapters import (  # noqa: F401  (check_move_speed re-exported)
    AdapterState,
    CapabilityAdapter,
    check_move_speed,
    register_adapter,
)
from apyrobo.core.health import ConnectionHealth
from apyrobo.core.schemas import (
    Capability,
    CapabilityType,
    RobotCapability,
    SensorInfo,
    SensorType,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------


def _load_yaml_file(path: str) -> dict[str, Any]:
    """Load YAML config if available; returns empty dict on failure."""
    if not path or not os.path.exists(path):
        return {}
    try:
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
            return data if isinstance(data, dict) else {}
    except Exception as e:
        logger.warning("Failed to load ROS2 config YAML %s: %s", path, e)
        return {}


HEALTH_OPTION_NAMES = ("timeout_seconds", "backoff_base", "backoff_max", "max_retries")


def _check_health_options(options: Any) -> dict[str, Any]:
    """Validate ``health_options`` for the monitor connect() builds."""
    if options is None:
        return {}
    if not isinstance(options, dict):
        raise ValueError(
            f"health_options must be a dict, got {type(options).__name__}"
        )
    unknown = sorted(set(options) - set(HEALTH_OPTION_NAMES))
    if unknown:
        raise ValueError(
            f"unknown health_options {unknown}; "
            f"accepted: {', '.join(HEALTH_OPTION_NAMES)}"
        )
    return dict(options)


def _apply_namespace(config: dict[str, Any], namespace: str | None) -> dict[str, Any]:
    """Prefix configured topic names with namespace (RT-01)."""
    if not namespace:
        return dict(config)
    ns = namespace.strip()
    if not ns:
        return dict(config)
    if not ns.startswith("/"):
        ns = f"/{ns}"
    ns = ns.rstrip("/")

    out = dict(config)
    for key, value in list(out.items()):
        if not isinstance(value, str):
            continue
        if key.endswith("_action"):
            continue
        if not value.startswith("/"):
            out[key] = f"{ns}/{value}"
        else:
            out[key] = f"{ns}{value}"
    return out


def _ros_compat_layer() -> dict[str, str]:
    """RT-10: expose active ROS distro compatibility metadata."""
    distro = os.getenv("ROS_DISTRO", "humble").lower()
    if distro in {"humble", "iron", "jazzy"}:
        return {"distro": distro, "status": "supported"}
    return {"distro": distro, "status": "unknown"}


# ---------------------------------------------------------------------------
# ROS 2 imports — fail gracefully without a sourced ROS 2
# ---------------------------------------------------------------------------

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.action import ActionClient
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from geometry_msgs.msg import Twist, PoseStamped, Quaternion
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import LaserScan, Image, Imu
    from nav2_msgs.action import ComputePathToPose, NavigateToPose
    from action_msgs.msg import GoalStatus
    from action_msgs.srv import CancelGoal
    import tf_transformations  # euler/quaternion conversion

    _HAS_ROS2 = True
    _ROS2_IMPORT_ERROR: str | None = None
except ImportError as _exc:
    import warnings
    _HAS_ROS2 = False
    _ROS2_IMPORT_ERROR = str(_exc)
    warnings.warn(
        f"ROS 2 import failed ({_exc}) — the ros2:// adapter will not be "
        "available. Robot.discover('ros2://...') will raise RuntimeError. "
        "To use ros2://, source ROS 2 first (for example "
        "'source /opt/ros/jazzy/setup.bash') and run APYROBO with that "
        "Python, on the robot or on a machine on its ROS_DOMAIN_ID. "
        "See docs/first-real-robot.md.",
        stacklevel=1,
    )


# tf2_ros is separate: without it ros2:// still works, on /odom positions.
try:
    from rclpy.time import Time as _RosTime
    from tf2_ros import Buffer as _TfBuffer
    from tf2_ros import TransformListener as _TfListener
    _HAS_TF2 = True
except ImportError:
    _HAS_TF2 = False

# nav2_msgs/SpeedLimit caps the speed of a Nav2 drive (controller_server reads
# it on the speed_limit topic). Without it, Nav2 drives stay unlimited.
try:
    from nav2_msgs.msg import SpeedLimit
except Exception:  # ImportError, or a partial nav2_msgs install
    SpeedLimit = None

try:
    from rcl_interfaces.srv import GetParameters
except Exception:
    GetParameters = None


#: Nav2 controller plugins whose own top speed ``ros2://`` reads, and the
#: parameter (under the controller's id, e.g. ``FollowPath.max_speed_xy``)
#: that holds it. Names from Nav2's source: DWB
#: dwb_plugins/src/kinematic_parameters.cpp ``max_speed_xy``, MPPI
#: optimizer.cpp ``vx_max`` (humble to lyrical). Regulated Pure Pursuit reads
#: ``desired_linear_vel`` up to kilted; lyrical renamed it ``max_linear_vel``
#: (parameter_handler.cpp keeps the old name, with a deprecation warning, when
#: it is set, and only then leaves the new one undeclared), so both are tried,
#: the old name first.
NAV2_CONTROLLER_MAX_PARAMS: dict[str, tuple[str, ...]] = {
    "dwb_core::DWBLocalPlanner": ("max_speed_xy",),
    "nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController": (
        "desired_linear_vel", "max_linear_vel",
    ),
    "nav2_mppi_controller::MPPIController": ("vx_max",),
}

#: The first parameter name of each plugin above (kept for callers of 4.1).
NAV2_CONTROLLER_MAX_PARAM = {
    plugin: names[0] for plugin, names in NAV2_CONTROLLER_MAX_PARAMS.items()
}


def nav2_controller_max_params(plugin: Any) -> tuple[str, ...]:
    """The parameters that may hold *plugin*'s top speed, in the order to try."""
    if not isinstance(plugin, str):
        return ()
    return NAV2_CONTROLLER_MAX_PARAMS.get(plugin.strip().replace("/", "::"), ())


def nav2_controller_max_param(plugin: Any) -> str | None:
    """The first parameter holding *plugin*'s top speed, or None for other plugins."""
    names = nav2_controller_max_params(plugin)
    return names[0] if names else None


def _parameter_value(value: Any) -> Any:
    """A Python value from an rcl_interfaces/ParameterValue; None if unset."""
    kind = getattr(value, "type", None)
    if kind == 1:
        return bool(value.bool_value)
    if kind == 2:
        return int(value.integer_value)
    if kind == 3:
        return float(value.double_value)
    if kind == 4:
        return str(value.string_value)
    if kind == 9:
        return [str(v) for v in value.string_array_value]
    return None


def nav2_speed_limit_value(speed: float | None, controller_max: float | None) -> float:
    """The m/s value to publish on Nav2's speed_limit topic for a move.

    0 lifts the limit (Nav2's NO_SPEED_LIMIT), so the controller runs at its
    own configured speed. A limit at or above the controller's own top speed
    is never published: Regulated Pure Pursuit and MPPI would raise their
    target to it, and DWB would ignore it and keep an earlier, lower limit.
    With *controller_max* unknown the speed is published as is.
    """
    if speed is None or not math.isfinite(speed) or speed <= 0:
        return 0.0
    if controller_max is not None and speed >= controller_max:
        return 0.0
    return float(speed)


# ---------------------------------------------------------------------------
# Navigation state
# ---------------------------------------------------------------------------

class RobotState(str, Enum):
    """RT-06: high-level robot execution state machine."""
    IDLE = "idle"
    NAVIGATING = "navigating"
    MANIPULATING = "manipulating"
    E_STOPPED = "e_stopped"


class NavState(str, Enum):
    """State of the current navigation goal."""
    IDLE = "idle"
    NAVIGATING = "navigating"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"


class Ros2NavigationError(RuntimeError):
    """Raised by ROS2Adapter.move() when the robot did not reach the goal.

    Covers a goal Nav2 rejected or aborted, a goal Nav2 never answered, a
    navigation timeout (Nav2 or the cmd_vel fallback) and a goal cancelled by
    stop() or emergency_stop() before it finished. ``nav_state`` holds the
    final NavState.
    """

    def __init__(self, message: str, nav_state: NavState) -> None:
        super().__init__(message)
        self.nav_state = nav_state


# ---------------------------------------------------------------------------
# ROS 2 Node Manager (singleton)
# ---------------------------------------------------------------------------

class _ROS2NodeManager:
    """
    Singleton that manages rclpy initialisation and a shared executor.

    All adapters share one rclpy node with a background spin thread.
    This avoids the common pitfall of multiple rclpy.init() calls.
    """

    _instance: _ROS2NodeManager | None = None
    _node: Any = None
    _executor: Any = None
    _spin_thread: threading.Thread | None = None
    _lock = threading.Lock()

    @classmethod
    def get_node(cls) -> Any:
        if not _HAS_ROS2:
            raise RuntimeError(
                "rclpy is not installed. Source ROS 2 (Humble or Jazzy) "
                "before starting APYROBO; see docs/first-real-robot.md. "
                "Use 'mock://' for testing."
            )
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
                if not rclpy.ok():
                    rclpy.init()
                cls._node = rclpy.create_node("apyrobo_bridge")

                # Background spin so callbacks fire without blocking
                cls._executor = rclpy.executors.MultiThreadedExecutor()
                cls._executor.add_node(cls._node)
                cls._spin_thread = threading.Thread(
                    target=cls._executor.spin, daemon=True
                )
                cls._spin_thread.start()
                logger.info("ROS 2 bridge node initialised with background spin")
        return cls._node

    @classmethod
    def shutdown(cls, timeout_s: float = 5.0) -> None:
        """Clean shutdown — call on program exit, from the main thread.

        Stops the executor and waits up to ``timeout_s`` for the spin thread
        to return before the node and context go away. Leaving the spin
        thread running into interpreter exit aborts the process
        ("terminate called without an active exception").
        """
        with cls._lock:
            if cls._executor is not None:
                cls._executor.shutdown(timeout_sec=timeout_s)
            spin = cls._spin_thread
            if spin is not None and spin is not threading.current_thread():
                spin.join(timeout_s)
            if cls._node is not None:
                cls._node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
            cls._instance = None
            cls._node = None
            cls._executor = None
            cls._spin_thread = None

    @classmethod
    def started(cls) -> bool:
        """True once a ros2:// adapter has created the shared node."""
        return cls._instance is not None


# ---------------------------------------------------------------------------
# QoS profiles
# ---------------------------------------------------------------------------

def _sensor_qos() -> Any:
    """QoS for sensor topics (best-effort, volatile)."""
    if not _HAS_ROS2:
        return None
    return QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
        depth=5,
    )


# ---------------------------------------------------------------------------
# ROS 2 Adapter — only registered if rclpy is available
# ---------------------------------------------------------------------------

if _HAS_ROS2:

    @register_adapter("ros2")
    class ROS2Adapter(CapabilityAdapter):
        """
        Production adapter for ROS 2 robots (real or Gazebo simulated).

        Navigation strategy:
            1. Prefer Nav2 NavigateToPose action if available
            2. Fall back to cmd_vel proportional controller

        Pose tracking:
            - Subscribes to /odom with best-effort QoS
            - Extracts yaw from quaternion for heading

        Capability discovery:
            - Introspects live ROS 2 topics
            - Maps found topics to APYROBO capability types
        """

        #: The /cmd_vel fallback drives at this speed when a move has none.
        default_speed = 0.5

        @property
        def speed_limit_applies(self) -> bool:
            """Whether the speed a move is sent reaches the robot.

            The /cmd_vel fallback drives at it. Through Nav2 it holds only
            when something (Nav2's controller_server) listens on the
            speed_limit topic this adapter publishes before each goal.
            """
            if not self._has_nav2:
                return True
            pub = getattr(self, "_speed_limit_pub", None)
            if pub is None:
                return False
            try:
                return int(pub.get_subscription_count()) > 0
            except Exception:
                return False

        # Default topic/action mappings (TurtleBot4-compatible)
        DEFAULT_CONFIG = {
            "cmd_vel": "/cmd_vel",
            "odom": "/odom",
            "scan": "/scan",
            "camera": "/oakd/rgb/preview/image_raw",
            "depth": "/oakd/stereo/image_raw",
            "imu": "/imu",
            "nav2_action": "navigate_to_pose",
            "speed_limit": "speed_limit",
            "nav2_plan_action": "compute_path_to_pose",
            "nav2_controller_server": "controller_server",
        }

        # Navigation tuning
        NAV_TIMEOUT_SEC = 120.0
        NAV2_SERVER_WAIT_SEC = 5.0
        ODOM_WAIT_SEC = 5.0
        MAP_TF_WAIT_SEC = 2.0
        # A map transform older than this, against the odometry message that
        # asked for it, means localisation stopped; /odom is then the honest
        # answer. Compared with the message stamp so sim time works.
        MAP_TF_MAX_AGE_SEC = 2.0
        GOAL_ACCEPT_TIMEOUT_SEC = 10.0
        # Reading the controller's top speed at start, per service call.
        CONTROLLER_PARAM_TIMEOUT_SEC = 1.0
        # Resend an unanswered goal after this long. The first goal from a
        # freshly started node can be lost: Nav2 logs "Failed to send goal
        # response (timeout)" when it has not yet discovered our response
        # reader, and the client never hears back.
        GOAL_RESEND_SEC = 2.0
        # How long stop() waits for Nav2 to confirm that its goals are cancelled.
        CANCEL_WAIT_SEC = 5.0
        PLAN_TIMEOUT_SEC = 10.0
        GOAL_TOLERANCE_M = 0.25
        CMD_VEL_HZ = 10.0
        PROPORTIONAL_GAIN_LINEAR = 0.8
        PROPORTIONAL_GAIN_ANGULAR = 2.0

        def __init__(self, robot_name: str, **kwargs: Any) -> None:
            super().__init__(robot_name, **kwargs)
            self._node = _ROS2NodeManager.get_node()
            self._cb_group = ReentrantCallbackGroup()

            # Merge user config over defaults + optional YAML + namespace (RT-01)
            yaml_path = kwargs.get("config_yaml")
            yaml_data = _load_yaml_file(yaml_path)
            yaml_cfg = yaml_data.get("ros2_bridge", yaml_data) if isinstance(yaml_data, dict) else {}

            self._config = dict(self.DEFAULT_CONFIG)
            if isinstance(yaml_cfg, dict):
                self._config.update(yaml_cfg.get("topics", {}))
                for key in (
                    "nav2_action", "nav2_plan_action", "speed_limit",
                    "nav2_controller_server",
                    "cmd_vel", "odom", "scan", "camera", "depth", "imu",
                ):
                    if key in yaml_cfg:
                        self._config[key] = yaml_cfg[key]
            self._config.update(kwargs.get("config", {}))

            self._namespace = kwargs.get("namespace") or (yaml_cfg.get("namespace") if isinstance(yaml_cfg, dict) else None)
            self._config = _apply_namespace(self._config, self._namespace)

            # Configurable timeouts/QoS (RT-02/RT-03)
            self._nav_timeout_sec = float(kwargs.get("nav_timeout_sec", yaml_cfg.get("nav_timeout_sec", self.NAV_TIMEOUT_SEC) if isinstance(yaml_cfg, dict) else self.NAV_TIMEOUT_SEC))
            self._nav2_server_wait_sec = float(kwargs.get("nav2_server_wait_sec", yaml_cfg.get("nav2_server_wait_sec", self.NAV2_SERVER_WAIT_SEC) if isinstance(yaml_cfg, dict) else self.NAV2_SERVER_WAIT_SEC))
            self._odom_wait_sec = float(kwargs.get("odom_wait_sec", yaml_cfg.get("odom_wait_sec", self.ODOM_WAIT_SEC) if isinstance(yaml_cfg, dict) else self.ODOM_WAIT_SEC))
            plan_timeout_default = (
                yaml_cfg.get("plan_timeout_sec", self.PLAN_TIMEOUT_SEC)
                if isinstance(yaml_cfg, dict) else self.PLAN_TIMEOUT_SEC
            )
            self._plan_timeout_sec = float(kwargs.get("plan_timeout_sec", plan_timeout_default))
            self._goal_accept_timeout_sec = float(kwargs.get("goal_accept_timeout_sec", yaml_cfg.get("goal_accept_timeout_sec", self.GOAL_ACCEPT_TIMEOUT_SEC) if isinstance(yaml_cfg, dict) else self.GOAL_ACCEPT_TIMEOUT_SEC))
            resend_default = (
                yaml_cfg.get("goal_resend_sec", self.GOAL_RESEND_SEC)
                if isinstance(yaml_cfg, dict) else self.GOAL_RESEND_SEC
            )
            self._goal_resend_sec = float(kwargs.get("goal_resend_sec", resend_default))
            self._odom_reliability = str(kwargs.get("odom_reliability", yaml_cfg.get("odom_reliability", "best_effort") if isinstance(yaml_cfg, dict) else "best_effort")).lower()

            # Feedback hook for RT-08
            self._feedback_handler: Any = kwargs.get("feedback_handler")
            self._floor_maps: dict[str, str] = {}
            self._current_floor: str | None = None
            self._compat = _ros_compat_layer()

            # Health monitoring (created/started in connect())
            self._health_monitor: ConnectionHealth | None = kwargs.get("health_monitor")
            self._auto_health: bool = bool(kwargs.get("auto_health", True))
            # Settings for the monitor connect() builds; that monitor is the
            # one the /odom callback feeds.
            self._health_options = _check_health_options(kwargs.get("health_options"))

            # --- Publishers ---
            self._cmd_vel_pub = self._node.create_publisher(
                Twist, self._config["cmd_vel"], 10,
            )

            # --- State ---
            self._position = (0.0, 0.0)
            self._orientation = 0.0  # yaw in radians
            self._nav_state = NavState.IDLE
            self._state_machine = RobotState.IDLE
            self._goal_handle: Any = None
            self._stop_pending = False  # a stop Nav2 has not confirmed
            self._has_odom = False
            self._last_odom_time: float | None = None  # time.monotonic()
            self._has_nav2 = False
            self._position_frame = "odom"
            self._map_frame_logged: bool | None = None
            # The odometry's child frame, which the map lookups ask for.
            self._base_frame = "base_link"
            # Where the robot is after the last Nav2 success (see last_arrival).
            self._arrival: dict[str, Any] | None = None
            self._tf_buffer: Any = None
            self._tf_listener: Any = None
            self._map_tf_wait_sec = float(kwargs.get("map_tf_wait_sec", self.MAP_TF_WAIT_SEC))
            if _HAS_TF2:
                try:
                    self._tf_buffer = _TfBuffer()
                    self._tf_listener = _TfListener(self._tf_buffer, self._node)
                except Exception as e:
                    self._tf_buffer = None
                    logger.warning("Could not listen to TF, positions stay on /odom: %s", e)

            # --- Odometry subscriber ---
            self._odom_sub = self._node.create_subscription(
                Odometry,
                self._config["odom"],
                self._odom_callback,
                self._odom_qos(),
                callback_group=self._cb_group,
            )

            # --- Nav2 action client ---
            try:
                self._nav2_client = ActionClient(
                    self._node,
                    NavigateToPose,
                    self._config["nav2_action"],
                    callback_group=self._cb_group,
                )
                # Wait briefly for Nav2 to appear
                self._has_nav2 = self._nav2_client.wait_for_server(timeout_sec=self._nav2_server_wait_sec)
                if self._has_nav2:
                    logger.info("Nav2 action server found")
                else:
                    logger.warning("Nav2 action server not found — using cmd_vel fallback")
            except Exception as e:
                logger.warning("Could not create Nav2 action client: %s", e)
                self._nav2_client = None
                self._has_nav2 = False

            # --- Nav2 cancel service: an ActionClient can only cancel its own goals ---
            self._cancel_client: Any = None
            if self._has_nav2:
                self._cancel_client = self._node.create_client(
                    CancelGoal,
                    f"{self._config['nav2_action']}/_action/cancel_goal",
                    callback_group=self._cb_group,
                )

            # --- Nav2 speed limit, published before each goal ---
            # Reliable + transient local: matches Nav2's subscriber whether it
            # is volatile or transient local.
            self._speed_limit_pub: Any = None
            if self._has_nav2 and SpeedLimit is not None:
                try:
                    self._speed_limit_pub = self._node.create_publisher(
                        SpeedLimit,
                        self._config["speed_limit"],
                        QoSProfile(
                            reliability=ReliabilityPolicy.RELIABLE,
                            durability=DurabilityPolicy.TRANSIENT_LOCAL,
                            depth=1,
                        ),
                    )
                except Exception as e:
                    logger.warning("Could not create the Nav2 speed limit publisher: %s", e)
                    self._speed_limit_pub = None
            elif self._has_nav2:
                logger.warning(
                    "nav2_msgs/SpeedLimit is not available: Nav2 drives run at "
                    "the controller's configured speed"
                )

            # --- The controller's own top speed, read once ---
            self._controller_param_timeout_sec = float(
                kwargs.get("controller_param_timeout_sec", self.CONTROLLER_PARAM_TIMEOUT_SEC)
            )
            self._controller_plugin: str | None = None
            self._controller_max: float | None = None
            if self._speed_limit_pub is not None:
                try:
                    self._controller_plugin, self._controller_max = (
                        self._read_controller_max()
                    )
                except Exception as e:
                    logger.warning("Could not read Nav2's controller parameters: %s", e)
                if self._controller_max is not None:
                    logger.info(
                        "Nav2 controller %s tops out at %.2f m/s; speed limits at or "
                        "above it are not sent", self._controller_plugin, self._controller_max,
                    )
                else:
                    logger.warning(
                        "Nav2 speed limits are not checked against the controller's "
                        "own top speed (controller %s): a limit above it can raise "
                        "a Regulated Pure Pursuit or MPPI robot's speed",
                        self._controller_plugin or "unknown",
                    )

            # --- Nav2 planner client, used to check a route before driving it ---
            self._plan_client: Any = None
            if self._has_nav2:
                try:
                    self._plan_client = ActionClient(
                        self._node,
                        ComputePathToPose,
                        self._config["nav2_plan_action"],
                        callback_group=self._cb_group,
                    )
                except Exception as e:
                    logger.warning("Could not create Nav2 planner client: %s", e)

            # Wait for first odometry message
            t0 = time.time()
            while not self._has_odom and (time.time() - t0) < self._odom_wait_sec:
                time.sleep(0.1)
            if self._has_odom:
                logger.info("Odometry online — position: (%.2f, %.2f)", *self._position)
            else:
                logger.warning("No odometry received within %.1fs — position may be stale", self._odom_wait_sec)

            # Goals and zones are in map, so give localisation a moment to
            # answer before the first position is read.
            if self._has_nav2 and self._has_odom and self._tf_buffer is not None:
                t0 = time.time()
                while self._position_frame != "map" and (time.time() - t0) < self._map_tf_wait_sec:
                    time.sleep(0.1)

            # The node is on the ROS graph, so the adapter is connected now:
            # get_health()["state"] and is_connected said "disconnected" on a
            # working robot until connect() ran, and apyrobo mcp never calls
            # it for ros2://. connect() still starts the odometry monitor.
            self._state = AdapterState.CONNECTED

            logger.info(
                "ROS2Adapter ready for %s [nav2=%s, odom=%s, pos=(%.1f, %.1f)]",
                robot_name, self._has_nav2, self._has_odom, *self._position,
            )

        # ==================================================================
        # Odometry
        # ==================================================================

        def _odom_callback(self, msg: Odometry) -> None:
            """Update the pose: in map when TF can give it, else from odometry."""
            map_pose = self._lookup_map_pose(msg)
            if map_pose is not None:
                self._position, self._orientation = map_pose
                self._position_frame = "map"
            else:
                pos = msg.pose.pose.position
                self._position = (pos.x, pos.y)
                self._orientation = self._quat_to_yaw(msg.pose.pose.orientation)
                self._position_frame = "odom"
            self._log_position_frame()
            self._last_odom_time = time.monotonic()
            self._has_odom = True
            if self._health_monitor is not None:
                self._health_monitor.record_odom()

        def _lookup_map_pose(self, msg: Odometry) -> tuple[tuple[float, float], float] | None:
            """The map-to-base transform, or None if there is no fresh one."""
            if self._tf_buffer is None:
                return None
            base_frame = msg.child_frame_id
            if not isinstance(base_frame, str) or not base_frame:
                base_frame = "base_link"
            self._base_frame = base_frame
            try:
                tf = self._tf_buffer.lookup_transform("map", base_frame, _RosTime())
                tf_time = self._stamp_sec(tf.header.stamp)
                odom_time = self._stamp_sec(msg.header.stamp)
                # A stamp of 0 is a static transform, which never goes stale.
                if tf_time and odom_time - tf_time > self.MAP_TF_MAX_AGE_SEC:
                    return None
                t = tf.transform.translation
                return (float(t.x), float(t.y)), self._quat_to_yaw(tf.transform.rotation)
            except Exception:
                # tf2's lookup errors: no map frame yet, or never will be.
                return None

        @staticmethod
        def _stamp_sec(stamp: Any) -> float:
            return float(stamp.sec) + float(stamp.nanosec) * 1e-9

        def _log_position_frame(self) -> None:
            """One line each time the source of the position changes."""
            in_map = self._position_frame == "map"
            if in_map == self._map_frame_logged:
                return
            if in_map:
                logger.info("Position now comes from the map-to-base transform")
            else:
                logger.warning(
                    "No map-to-base transform: position comes from /odom, which "
                    "can differ from the map frame that goals and zones use"
                )
            self._map_frame_logged = in_map

        @staticmethod
        def _quat_to_yaw(q: Quaternion) -> float:
            """Extract yaw from quaternion (avoids tf_transformations dependency)."""
            siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
            cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
            return math.atan2(siny_cosp, cosy_cosp)

        @staticmethod
        def _yaw_to_quat(yaw: float) -> Quaternion:
            """Convert yaw angle to quaternion."""
            q = Quaternion()
            q.w = math.cos(yaw / 2.0)
            q.x = 0.0
            q.y = 0.0
            q.z = math.sin(yaw / 2.0)
            return q

        def _odom_qos(self) -> Any:
            """RT-03: configurable odometry reliability to avoid silent QoS mismatch."""
            reliability = (
                ReliabilityPolicy.RELIABLE
                if self._odom_reliability == "reliable"
                else ReliabilityPolicy.BEST_EFFORT
            )
            return QoSProfile(
                reliability=reliability,
                durability=DurabilityPolicy.VOLATILE,
                depth=5,
            )

        def get_pose(self) -> tuple[float, float, float]:
            """RT-04: return current pose as (x, y, yaw)."""
            return (self._position[0], self._position[1], self._orientation)

        # ==================================================================
        # Capability discovery
        # ==================================================================

        def get_capabilities(self) -> RobotCapability:
            """
            Introspect live ROS 2 topics and build the capability profile.

            This is called once and cached by Robot.capabilities().
            """
            topic_list = self._node.get_topic_names_and_types()
            topic_map = {name: types for name, types in topic_list}
            topic_names = set(topic_map.keys())

            capabilities = []
            sensors = []

            # --- Navigation ---
            if self._has_nav2 or self._config["cmd_vel"] in topic_names:
                capabilities.append(Capability(
                    capability_type=CapabilityType.NAVIGATE,
                    name="navigate_to",
                    description=(
                        "Navigate to 2D position via Nav2"
                        if self._has_nav2 else
                        "Navigate to 2D position via cmd_vel (proportional)"
                    ),
                    parameters={
                        "x": "float — target X in map frame",
                        "y": "float — target Y in map frame",
                        "speed": "float (optional) — max speed in m/s",
                    },
                ))

            # --- Sensors ---
            sensor_checks = [
                (self._config["scan"], SensorType.LIDAR, "lidar0", 10.0,
                 ["sensor_msgs/msg/LaserScan"]),
                (self._config["camera"], SensorType.CAMERA, "camera0", 30.0,
                 ["sensor_msgs/msg/Image"]),
                (self._config.get("depth", ""), SensorType.DEPTH, "depth0", 15.0,
                 ["sensor_msgs/msg/Image"]),
                (self._config["imu"], SensorType.IMU, "imu0", 100.0,
                 ["sensor_msgs/msg/Imu"]),
            ]
            for topic, stype, sid, hz, expected_types in sensor_checks:
                if topic in topic_names:
                    sensors.append(SensorInfo(
                        sensor_id=sid,
                        sensor_type=stype,
                        topic=topic,
                        hz=hz,
                    ))

            # --- Service-based capabilities (future) ---
            # Check for MoveIt action servers → CapabilityType.PICK, PLACE, MANIPULATE

            return RobotCapability(
                robot_id=self.robot_name,
                name=f"ROS2-{self.robot_name}",
                capabilities=capabilities,
                sensors=sensors,
                max_speed=1.0,
                metadata={
                    "adapter": "ros2",
                    "nav2_available": self._has_nav2,
                    "topics_found": len(topic_names),
                    "odom_online": self._has_odom,
                    "position_frame": self._position_frame,
                    "namespace": self._namespace,
                    "odom_reliability": self._odom_reliability,
                    "ros_compat": self._compat,
                },
            )

        # ==================================================================
        # Navigation — Nav2 (preferred)
        # ==================================================================

        @property
        def plans_own_path(self) -> bool:
            """Nav2 picks the route; the cmd_vel fallback drives straight."""
            return self._has_nav2

        def plan_path(self, x: float, y: float) -> list[tuple[float, float]]:
            """
            Ask Nav2 for its route to (x, y) without moving, as (x, y) map points.

            Raises Ros2NavigationError when no route comes back: planner not
            running, goal rejected, planning failed or timed out. Nav2 may
            still drive a different path than this one (controller, replans).
            """
            client = getattr(self, "_plan_client", None)
            if client is None or not client.wait_for_server(
                timeout_sec=self._nav2_server_wait_sec
            ):
                raise Ros2NavigationError("Nav2 planner is not available", NavState.FAILED)

            goal_msg = ComputePathToPose.Goal()
            goal_msg.goal = PoseStamped()
            goal_msg.goal.header.frame_id = "map"
            goal_msg.goal.header.stamp = self._node.get_clock().now().to_msg()
            goal_msg.goal.pose.position.x = x
            goal_msg.goal.pose.position.y = y
            goal_msg.goal.pose.orientation = self._yaw_to_quat(0.0)
            goal_msg.use_start = False  # plan from the robot's current pose

            deadline = time.time() + self._plan_timeout_sec
            handle = self._send_plan_goal(client, goal_msg, deadline)
            if not handle.accepted:
                raise Ros2NavigationError("Nav2 planner rejected the goal", NavState.FAILED)
            response = self._wait_for_plan(handle.get_result_async(), deadline)
            if response.status != GoalStatus.STATUS_SUCCEEDED:
                raise Ros2NavigationError(
                    f"Nav2 found no route to ({x:.2f}, {y:.2f}) (status={response.status})",
                    NavState.FAILED,
                )
            return [
                (p.pose.position.x, p.pose.position.y)
                for p in response.result.path.poses
            ]

        def _send_plan_goal(self, client: Any, goal_msg: Any, deadline: float) -> Any:
            """
            Send the plan goal, resending it while no answer comes back.

            The first goal from a fresh process can lose its answer (see
            GOAL_RESEND_SEC). A plan moves nothing, so sending it again is
            safe; whichever send is answered first gives the handle.
            """
            resend_sec = getattr(self, "_goal_resend_sec", self.GOAL_RESEND_SEC)
            sent: list[Any] = []
            while True:
                sent.append(client.send_goal_async(goal_msg))
                resend_at = time.time() + resend_sec if resend_sec > 0 else deadline
                give_up_at = min(resend_at, deadline)
                while time.time() <= give_up_at:
                    for future in sent:
                        if future.done():
                            return future.result()
                    time.sleep(0.02)
                if give_up_at >= deadline:
                    raise Ros2NavigationError(
                        "Nav2 planner did not answer in time", NavState.TIMED_OUT
                    )

        def _wait_for_plan(self, future: Any, deadline: float) -> Any:
            """Block on a planner future; the node's executor completes it."""
            while not future.done():
                if time.time() > deadline:
                    raise Ros2NavigationError(
                        "Nav2 planner did not answer in time", NavState.TIMED_OUT
                    )
                time.sleep(0.02)
            return future.result()

        def move(self, x: float, y: float, speed: float | None = None) -> None:
            """
            Navigate to (x, y) using Nav2 if available, else cmd_vel.

            This is a blocking call: it returns once the goal is reached and
            raises Ros2NavigationError when it is not (goal rejected, aborted
            or never answered by Nav2, navigation timed out, or cancelled by
            stop()/emergency_stop() before it finished). A *speed* of 0,
            below 0, NaN or infinite raises ValueError before anything is
            sent: on /cmd_vel a negative speed drove the robot backwards and
            NaN was published as is. For the
            executor/agent, the blocking behavior is intentional: skills
            execute sequentially.
            """
            if self._state_machine == RobotState.E_STOPPED:
                raise RuntimeError("Robot is E_STOPPED; call reset_estop() before moving")
            check_move_speed(speed)
            self._state_machine = RobotState.NAVIGATING
            self._arrival = None
            if self._has_nav2:
                self._move_nav2(x, y, speed)
                if self._nav_state == NavState.SUCCEEDED:
                    self._arrival = self._arrival_check(x, y)
            else:
                self._move_cmd_vel(x, y, speed)
            if self._state_machine != RobotState.E_STOPPED:
                self._state_machine = RobotState.IDLE
            self._raise_if_goal_not_reached(x, y)

        @property
        def last_arrival(self) -> dict[str, Any] | None:
            """Where the robot stood when Nav2 last reported a goal SUCCEEDED.

            Nav2's success is its own goal checker's verdict, which can pass
            while the robot is short of the goal. This is the map-frame pose
            read from tf right after that success: ``position``, its
            ``distance_m`` from the goal and a ``note`` when it is farther
            than GOAL_TOLERANCE_M or cannot be read. None after a move that
            did not go through Nav2 or did not succeed.
            """
            return self._arrival

        def _arrival_check(self, x: float, y: float) -> dict[str, Any]:
            """Read the latest map-frame pose and compare it with the goal."""
            check: dict[str, Any] = {
                "goal": {"x": x, "y": y},
                "position": None,
                "distance_m": None,
                "tolerance_m": self.GOAL_TOLERANCE_M,
                "frame": "map",
            }
            pos = None
            if self._tf_buffer is not None:
                try:
                    tf = self._tf_buffer.lookup_transform("map", self._base_frame, _RosTime())
                    t = tf.transform.translation
                    pos = (float(t.x), float(t.y))
                except Exception as e:  # tf2's lookup errors
                    logger.debug("No map-frame pose after Nav2 success: %s", e)
            if pos is None or not all(math.isfinite(v) for v in pos):
                check["note"] = (
                    "Nav2 reported the goal reached, but no map-frame pose could be "
                    "read to confirm where the robot stopped."
                )
                return check
            dist = math.hypot(pos[0] - x, pos[1] - y)
            check["position"] = {"x": pos[0], "y": pos[1]}
            check["distance_m"] = round(dist, 3)
            if dist > self.GOAL_TOLERANCE_M:
                check["note"] = (
                    f"Nav2 reported the goal reached, but the robot's map-frame pose "
                    f"({pos[0]:.2f}, {pos[1]:.2f}) is {dist:.2f} m from it, more than "
                    f"{self.GOAL_TOLERANCE_M:.2f} m: it may have stopped short."
                )
                logger.warning(check["note"])
            return check

        _GOAL_NOT_REACHED = {
            NavState.FAILED: "was rejected or aborted by Nav2",
            NavState.TIMED_OUT: "timed out (no answer from Nav2, or navigation took too long)",
            NavState.CANCELLED: "was cancelled by stop() before the robot reached it",
        }

        def _raise_if_goal_not_reached(self, x: float, y: float) -> None:
            """Turn a failed, timed-out or cancelled goal into an exception."""
            reason = self._GOAL_NOT_REACHED.get(self._nav_state)
            if reason is None:
                return
            pos = self._position
            raise Ros2NavigationError(
                f"move to ({x:.2f}, {y:.2f}) {reason}; "
                f"robot is at ({pos[0]:.2f}, {pos[1]:.2f})",
                self._nav_state,
            )

        def _nav2_goal_yaw(self, x: float, y: float) -> float:
            """The heading sent with a Nav2 goal at (x, y).

            Normally the direction from the robot to the goal. A goal within
            GOAL_TOLERANCE_M already counts as reached for Nav2's goal checker,
            so all Nav2 would do is turn the robot to that direction, which
            from a few centimetres away can be straight back the way it came.
            The robot then faces away from wherever it drove from, and the
            next goal ahead of it starts with a half turn. For such a goal the
            robot keeps its current heading.
            """
            dx = x - self._position[0]
            dy = y - self._position[1]
            heading = self._orientation
            if math.hypot(dx, dy) <= self.GOAL_TOLERANCE_M and math.isfinite(heading):
                return float(heading)
            return math.atan2(dy, dx)

        def _move_nav2(self, x: float, y: float, speed: float | None = None) -> None:
            """Send a NavigateToPose goal to Nav2."""
            goal_msg = NavigateToPose.Goal()
            goal_msg.pose = PoseStamped()
            goal_msg.pose.header.frame_id = "map"
            goal_msg.pose.header.stamp = self._node.get_clock().now().to_msg()
            goal_msg.pose.pose.position.x = x
            goal_msg.pose.pose.position.y = y
            goal_msg.pose.pose.position.z = 0.0

            target_yaw = self._nav2_goal_yaw(x, y)
            goal_msg.pose.pose.orientation = self._yaw_to_quat(target_yaw)

            # A NavigateToPose goal has no speed: cap the drive through
            # Nav2's speed_limit topic instead. The limit stays set in Nav2
            # until the next one, so a move without a speed clears it.
            self._publish_nav2_speed_limit(speed)

            # Nav2 drives one goal at a time: this one replaces whatever an
            # unconfirmed stop may have left running.
            self._stop_pending = False
            self._nav_state = NavState.NAVIGATING
            logger.info(
                "Nav2: sending goal (%.2f, %.2f) yaw=%.1f°",
                x, y, math.degrees(target_yaw),
            )

            # Send the goal and block until it is accepted or rejected. A goal
            # with no answer after goal_resend_sec is sent again (see
            # GOAL_RESEND_SEC); answers to earlier sends are then stale.
            self._goal_handle = None
            resend_sec = getattr(self, "_goal_resend_sec", self.GOAL_RESEND_SEC)
            t0 = time.time()
            self._send_nav2_goal(goal_msg)
            last_send = t0
            while self._nav_state == NavState.NAVIGATING and self._goal_handle is None:
                time.sleep(0.05)
                now = time.time()
                if now - t0 > self._goal_accept_timeout_sec:
                    logger.error("Nav2: goal acceptance timed out")
                    self._nav_state = NavState.TIMED_OUT
                    return
                if resend_sec > 0 and now - last_send >= resend_sec:
                    logger.warning(
                        "Nav2: no answer to the goal after %.1fs, sending it again",
                        now - last_send,
                    )
                    self._send_nav2_goal(goal_msg)
                    last_send = now

            # Now block until navigation completes (with configurable timeout)
            t0 = time.time()
            while self._nav_state == NavState.NAVIGATING:
                time.sleep(0.1)
                if time.time() - t0 > self._nav_timeout_sec:
                    logger.error("Nav2: navigation timed out after %.0fs", self._nav_timeout_sec)
                    self._cancel_nav2()
                    self._nav_state = NavState.TIMED_OUT
                    return

            logger.info("Nav2: navigation finished — state=%s", self._nav_state.value)

        @property
        def speed_limit_shared(self) -> bool:
            """Whether another node also publishes on the speed_limit topic.

            A Nav2 costmap SpeedFilter publishes there by default, whenever the
            zone under the robot changes, and its message replaces the limit
            this adapter sent for the rest of the goal. Checked live, since
            such a node can start after this one.
            """
            if not self._has_nav2:
                return False
            pub = getattr(self, "_speed_limit_pub", None)
            if pub is None:
                return False
            topic = getattr(pub, "topic_name", None)
            if not isinstance(topic, str) or not topic:
                topic = self._config["speed_limit"]
            try:
                # count_publishers counts this adapter's own publisher too.
                return int(self._node.count_publishers(topic)) > 1
            except Exception:
                return False

        @property
        def speed_limit_checked(self) -> bool:
            """Whether a Nav2 speed limit is checked against the controller's top speed.

            True off Nav2 (the /cmd_vel fallback drives at the speed itself).
            """
            if not self._has_nav2:
                return True
            return getattr(self, "_controller_max", None) is not None

        def _read_controller_max(self) -> tuple[str | None, float | None]:
            """Nav2's controller plugin and its top speed in m/s, from controller_server.

            Only a single configured controller is read; with several, any
            unknown plugin or no answer, the top speed is None.
            """
            got = self._get_controller_params(["controller_plugins"])
            plugins = got.get("controller_plugins")
            if not (isinstance(plugins, list) and len(plugins) == 1
                    and isinstance(plugins[0], str)):
                return None, None
            controller_id = plugins[0]
            plugin = self._get_controller_params([f"{controller_id}.plugin"]).get(
                f"{controller_id}.plugin"
            )
            params = nav2_controller_max_params(plugin)
            if not params:
                return (plugin if isinstance(plugin, str) else None), None
            for param in params:
                # One name per request: controller_server answers nothing at all
                # when a request names a parameter it has not declared.
                name = f"{controller_id}.{param}"
                value = self._get_controller_params([name]).get(name)
                if value is None:
                    continue
                if (isinstance(value, (int, float)) and not isinstance(value, bool)
                        and math.isfinite(value) and value > 0):
                    return plugin, float(value)
                return plugin, None
            return plugin, None

        def _get_controller_params(self, names: list[str]) -> dict[str, Any]:
            """Read *names* from Nav2's controller_server; {} on no answer."""
            if GetParameters is None:
                return {}
            service = f"{self._config['nav2_controller_server']}/get_parameters"
            client = getattr(self, "_controller_param_client", None)
            if client is None:
                client = self._node.create_client(GetParameters, service)
                self._controller_param_client = client
            timeout = self._controller_param_timeout_sec
            if not client.wait_for_service(timeout_sec=timeout):
                return {}
            request = GetParameters.Request()
            request.names = list(names)
            future = client.call_async(request)
            t0 = time.time()
            while not future.done():
                if time.time() - t0 > timeout:
                    with contextlib.suppress(Exception):
                        future.cancel()
                    return {}
                time.sleep(0.02)
            response = future.result()
            values = list(getattr(response, "values", None) or [])
            return {
                name: _parameter_value(value) for name, value in zip(names, values, strict=False)
            }

        def _publish_nav2_speed_limit(self, speed: float | None) -> None:
            """Publish *speed* (m/s) as Nav2's speed limit; None or 0 lifts it.

            A speed at or above the controller's own top speed lifts it too.
            """
            pub = getattr(self, "_speed_limit_pub", None)
            if pub is None or SpeedLimit is None:
                if speed is not None:
                    logger.warning(
                        "Requested speed %.2f m/s is not applied: no Nav2 speed "
                        "limit publisher", speed,
                    )
                return
            controller_max = getattr(self, "_controller_max", None)
            value = nav2_speed_limit_value(speed, controller_max)
            if value == 0.0 and speed and controller_max is not None and speed >= controller_max:
                logger.info(
                    "Requested speed %.2f m/s is at or above the controller's own "
                    "%.2f m/s: lifting Nav2's speed limit instead", speed, controller_max,
                )
            msg = SpeedLimit()
            msg.percentage = False
            msg.speed_limit = value
            with contextlib.suppress(Exception):
                msg.header.stamp = self._node.get_clock().now().to_msg()
            pub.publish(msg)
            if not self.speed_limit_applies:
                logger.warning(
                    "Nav2 speed limit %.2f m/s published, but nothing listens on "
                    "%s: the drive runs at the controller's configured speed",
                    value, self._config["speed_limit"],
                )
            elif value:
                logger.info("Nav2 speed limit set to %.2f m/s", value)
            else:
                logger.info("Nav2 speed limit lifted")
            if self.speed_limit_shared:
                logger.warning(
                    "Another node also publishes on %s (a costmap speed filter, "
                    "for one): its next message replaces this limit mid-drive",
                    self._config["speed_limit"],
                )

        def _send_nav2_goal(self, goal_msg: Any) -> None:
            """Send one NavigateToPose goal; only the latest send's answer counts."""
            self._goal_send_seq = getattr(self, "_goal_send_seq", 0) + 1
            seq = self._goal_send_seq
            send_future = self._nav2_client.send_goal_async(
                goal_msg,
                feedback_callback=self._nav2_feedback,
            )
            send_future.add_done_callback(
                lambda f, seq=seq: self._nav2_goal_response(f, seq)
            )

        def _nav2_goal_response(self, future: Any, seq: int | None = None) -> None:
            """Callback when Nav2 accepts or rejects the goal."""
            if seq is not None and seq != getattr(self, "_goal_send_seq", seq):
                # Answer to a send that was superseded by a resend of the same
                # goal: cancel it if accepted so only the latest one runs.
                stale = future.result()
                if stale is not None and getattr(stale, "accepted", False):
                    logger.info("Nav2: cancelling a superseded copy of the goal")
                    stale.cancel_goal_async()
                return
            self._goal_handle = future.result()
            if not self._goal_handle.accepted:
                logger.error("Nav2: goal REJECTED")
                self._nav_state = NavState.FAILED
                return

            logger.info("Nav2: goal accepted — tracking")
            result_future = self._goal_handle.get_result_async()
            result_future.add_done_callback(self._nav2_result)

        def _nav2_feedback(self, feedback_msg: Any) -> None:
            """Callback for Nav2 progress feedback."""
            fb = feedback_msg.feedback
            pos = fb.current_pose.pose.position
            self._position = (pos.x, pos.y)
            self._orientation = self._quat_to_yaw(fb.current_pose.pose.orientation)
            # Nav2 reports in its global frame, normally map.
            frame = fb.current_pose.header.frame_id
            if isinstance(frame, str) and frame:
                self._position_frame = frame
            # distance_remaining is available in nav2_msgs Feedback
            dist = getattr(fb, "distance_remaining", None)
            if dist is not None:
                logger.debug("Nav2 feedback: pos=(%.2f, %.2f) remaining=%.2fm",
                             pos.x, pos.y, dist)
            if self._feedback_handler is not None:
                try:
                    self._feedback_handler({
                        "event": "nav2_feedback",
                        "position": (pos.x, pos.y),
                        "orientation": self._orientation,
                        "distance_remaining": float(dist) if dist is not None else None,
                        "state": self._nav_state.value,
                    })
                except Exception as e:
                    logger.warning("Nav2 feedback handler error: %s", e)

        def _nav2_result(self, future: Any) -> None:
            """Callback when Nav2 finishes the goal."""
            result = future.result()
            status = result.status

            if status == GoalStatus.STATUS_SUCCEEDED:
                self._nav_state = NavState.SUCCEEDED
                logger.info("Nav2: goal SUCCEEDED")
            elif status == GoalStatus.STATUS_CANCELED:
                self._nav_state = NavState.CANCELLED
                logger.info("Nav2: goal CANCELLED")
            else:
                self._nav_state = NavState.FAILED
                logger.error("Nav2: goal FAILED (status=%d)", status)

        def _cancel_nav2(self) -> None:
            """Cancel the current Nav2 goal."""
            if self._goal_handle is not None:
                logger.info("Nav2: cancelling current goal")
                self._wait_for_cancel([self._goal_handle.cancel_goal_async()])

        def _wait_for_cancel(self, futures: list[Any]) -> None:
            """Wait briefly for Nav2 to answer every cancel request in *futures*."""
            t0 = time.time()
            while (
                not all(f.done() for f in futures)
                and time.time() - t0 < self.CANCEL_WAIT_SEC
            ):
                time.sleep(0.05)

        def _cancel_every_nav2_goal(self) -> None:
            """Cancel every goal on the NavigateToPose action, whoever sent it.

            _stop_pending stays True until Nav2 confirms, also if its answer
            comes after the wait.
            """
            self._stop_pending = True
            futures = []
            every: Any = None
            if self._goal_handle is not None:
                logger.info("Nav2: cancelling current goal")
                futures.append(self._goal_handle.cancel_goal_async())
            if self._cancel_client is not None and self._cancel_client.service_is_ready():
                logger.info("Nav2: cancelling every goal on %s", self._config["nav2_action"])
                # An empty goal id and a zero stamp mean "all goals"
                # (action_msgs/srv/CancelGoal).
                every = self._cancel_client.call_async(CancelGoal.Request())
                every.add_done_callback(self._every_goal_cancelled)
                futures.append(every)
            self._wait_for_cancel(futures)
            if every is not None and every.done():
                # rclpy may run the callback a moment after done() turns True.
                self._every_goal_cancelled(every)
            if self._stop_pending:
                logger.error(
                    "Nav2 did not confirm the stop: the robot may still be moving. "
                    "Use its own e-stop"
                )

        def _every_goal_cancelled(self, future: Any) -> None:
            """Callback when Nav2 answers the request to cancel every goal."""
            response = future.result()
            if response is not None and response.return_code == CancelGoal.Response.ERROR_NONE:
                self._stop_pending = False

        # ==================================================================
        # Navigation — cmd_vel fallback (proportional controller)
        # ==================================================================

        def _move_cmd_vel(self, x: float, y: float, speed: float | None = None) -> None:
            """
            Proportional controller via cmd_vel — used when Nav2 is unavailable.

            Runs a control loop at CMD_VEL_HZ until within GOAL_TOLERANCE_M,
            timeout, or a stop(), cancel() or emergency_stop() from another
            thread.
            """
            speed = speed or self.default_speed
            self._nav_state = NavState.NAVIGATING
            dt = 1.0 / self.CMD_VEL_HZ
            t0 = time.time()

            controller_mode = self._config.get("cmd_vel_controller", "pure_pursuit")
            logger.info("cmd_vel: driving to (%.2f, %.2f) speed=%.2f mode=%s", x, y, speed, controller_mode)

            while self._cmd_vel_may_drive() and time.time() - t0 < self._nav_timeout_sec:
                dx = x - self._position[0]
                dy = y - self._position[1]
                distance = math.sqrt(dx * dx + dy * dy)

                if distance < self.GOAL_TOLERANCE_M:
                    self._publish_stop()
                    self._nav_state = NavState.SUCCEEDED
                    logger.info("cmd_vel: reached goal (dist=%.2fm)", distance)
                    return

                target_yaw = math.atan2(dy, dx)
                yaw_error = self._normalize_angle(target_yaw - self._orientation)

                twist = Twist()
                if controller_mode == "dwa":
                    # Lightweight DWA-like fallback: favor heading alignment before translation.
                    if abs(yaw_error) > 0.7:
                        twist.linear.x = 0.0
                    else:
                        twist.linear.x = min(speed, distance * self.PROPORTIONAL_GAIN_LINEAR)
                    twist.angular.z = max(-1.5, min(1.5, yaw_error * self.PROPORTIONAL_GAIN_ANGULAR))
                else:
                    # Pure-pursuit style proportional control on heading+distance.
                    lookahead = max(0.3, min(1.5, distance))
                    curvature = (2.0 * math.sin(yaw_error)) / lookahead
                    twist.linear.x = min(speed, distance * self.PROPORTIONAL_GAIN_LINEAR)
                    if abs(yaw_error) > 0.6:
                        twist.linear.x *= 0.25
                    twist.angular.z = max(-1.5, min(1.5, twist.linear.x * curvature * self.PROPORTIONAL_GAIN_ANGULAR))

                # Right before the speed goes out: a stop may have come in
                # since the top of the loop.
                if not self._cmd_vel_may_drive():
                    break
                self._cmd_vel_pub.publish(twist)
                time.sleep(dt)

            # Zero last, also after a stop that arrived between the check and
            # the publish above.
            self._publish_stop()
            if not self._cmd_vel_may_drive():
                self._nav_state = NavState.CANCELLED
                logger.info("cmd_vel: stopped before the goal")
                return

            # Timeout
            self._nav_state = NavState.TIMED_OUT
            logger.error("cmd_vel: timed out after %.0fs", self._nav_timeout_sec)

        def _cmd_vel_may_drive(self) -> bool:
            """False once stop(), cancel() or emergency_stop() ended the move."""
            return (
                self._nav_state == NavState.NAVIGATING
                and self._state_machine != RobotState.E_STOPPED
            )

        # ==================================================================
        # Stop
        # ==================================================================

        def stop(self) -> None:
            """Halt all motion, also a Nav2 goal that another program sent.

            Cancels every goal on the NavigateToPose action. If Nav2 does not
            confirm within CANCEL_WAIT_SEC, an error is logged and
            get_health()["stop_pending"] is True.
            """
            navigating = self._nav_state == NavState.NAVIGATING
            if self._has_nav2:
                # Zero first: the cancel below can wait seconds on a slow Nav2.
                self._publish_stop()
                self._cancel_every_nav2_goal()
            self._end_motion(navigating)
            logger.info("ROS2Adapter: STOPPED")

        def cancel(self) -> None:
            """Cancel the goal this adapter is driving to, and no other.

            Unlike stop(), it leaves a goal that another program sent running,
            and does nothing when this adapter is not driving.
            """
            if self._nav_state != NavState.NAVIGATING:
                return
            if self._has_nav2:
                self._publish_stop()
                self._cancel_nav2()
            self._end_motion(True)

        def _end_motion(self, navigating: bool) -> None:
            if navigating:
                self._nav_state = NavState.CANCELLED
            self._publish_stop()
            if self._state_machine != RobotState.E_STOPPED:
                self._state_machine = RobotState.IDLE

        def _publish_stop(self) -> None:
            """Publish zero velocity on cmd_vel."""
            self._cmd_vel_pub.publish(Twist())

        def emergency_stop(self) -> None:
            """RT-06: enter E_STOPPED state and publish zero velocity."""
            self._state_machine = RobotState.E_STOPPED
            if not self._has_nav2 and self._nav_state == NavState.NAVIGATING:
                # Ends the /cmd_vel loop, also if reset_estop() follows at once.
                self._nav_state = NavState.CANCELLED
            self._publish_stop()
            if self._has_nav2:
                self._cancel_every_nav2_goal()

        def get_health(self) -> dict[str, Any]:
            """Adapter health; stop_pending is True after a stop Nav2 has not confirmed."""
            return {**super().get_health(), "stop_pending": self._stop_pending}

        def reset_estop(self) -> None:
            """Leave E_STOPPED and return to IDLE."""
            if self._state_machine == RobotState.E_STOPPED:
                self._state_machine = RobotState.IDLE

        # ==================================================================
        # Lifecycle — health monitor wiring
        # ==================================================================

        def connect(self) -> None:
            """Establish connection and start the connection health monitor."""
            super().connect()
            if self._health_monitor is None and self._auto_health:
                self._health_monitor = ConnectionHealth(self, **self._health_options)
            if self._health_monitor is not None:
                self._health_monitor.start()

        def disconnect(self) -> None:
            """Disconnect and stop health monitoring."""
            if self._health_monitor is not None:
                self._health_monitor.stop()
            super().disconnect()

        @property
        def health(self) -> ConnectionHealth | None:
            """The ConnectionHealth instance, or None if connect() has not been called."""
            return self._health_monitor

        def set_feedback_handler(self, handler: Any) -> None:
            """RT-08: register callback for Nav2 progress payloads."""
            self._feedback_handler = handler

        def trigger_slam(self, mode: str = "online_async") -> bool:
            """RT-05: trigger slam_toolbox launch via Python API wrapper."""
            cmd = ["ros2", "launch", "slam_toolbox", "online_async_launch.py", f"slam_params_file:={mode}"]
            try:
                subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                logger.info("Triggered slam_toolbox launch: %s", " ".join(cmd))
                return True
            except Exception as e:
                logger.warning("Failed to trigger slam_toolbox: %s", e)
                return False

        def switch_floor_map(self, floor_id: str, map_yaml: str) -> bool:
            """RT-09: load/switch map yaml for a floor via map_server service CLI."""
            cmd = ["ros2", "service", "call", "/map_server/load_map", "nav2_msgs/srv/LoadMap", f"{{map_url: '{map_yaml}'}}"]
            try:
                subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self._floor_maps[floor_id] = map_yaml
                self._current_floor = floor_id
                return True
            except Exception as e:
                logger.warning("Failed to switch floor map: %s", e)
                return False

        # ==================================================================
        # Helpers
        # ==================================================================

        @staticmethod
        def _normalize_angle(angle: float) -> float:
            """Normalize angle to [-pi, pi]."""
            while angle > math.pi:
                angle -= 2 * math.pi
            while angle < -math.pi:
                angle += 2 * math.pi
            return angle

        @property
        def position(self) -> tuple[float, float]:
            return self._position

        @property
        def orientation(self) -> float:
            return self._orientation

        @property
        def position_frame(self) -> str:
            """The frame position is in: "map", or "odom" as the fallback."""
            return self._position_frame

        # Robot.get_position()/get_orientation() and the SafetyEnforcer read
        # these; without them the base class answers (0, 0) and 0 rad, so the
        # odometry watchdog saw a robot that never left the origin.
        def get_position(self) -> tuple[float, float]:
            return self._position

        def get_position_age(self) -> float | None:
            """Seconds since the last odometry message; None before the first.

            Nav2's feedback also sets the position but does not count here:
            it can repeat the last transform after odometry has stopped.
            """
            last = self._last_odom_time
            return None if last is None else time.monotonic() - last

        def get_orientation(self) -> float:
            return self._orientation

        @property
        def nav_state(self) -> NavState:
            return self._nav_state

        @property
        def is_moving(self) -> bool:
            return self._nav_state == NavState.NAVIGATING

        @property
        def robot_state(self) -> RobotState:
            return self._state_machine
