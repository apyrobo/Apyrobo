"""One ``apyrobo mcp`` server per robot on a machine.

Inside one server, motion is one call at a time. Two servers started on the
same robot (say Claude Desktop and Cursor both configured for
``ros2://turtlebot4``) would each drive it. The first motion call of a server
takes an exclusive advisory lock on a file named from the robot in the user's
temp directory, and holds it for the server's life; a second server on the same
robot and machine is refused with the first one's pid. A ``ros2://`` robot is
the ROS 2 domain, not the name after ``ros2://``: the adapter drives
``/cmd_vel`` and ``navigate_to_pose`` on ``ROS_DOMAIN_ID`` whatever the name.

The lock is advisory and per machine: a server on another computer, or a
program that does not use this lock, is not stopped. Adapters that run
entirely inside the process (``mock://``, ``gazebo://``, ``isaac://``) take no
lock, since each server has its own robot there.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import IO, Any

# Schemes whose robot lives inside the server's own process.
IN_PROCESS_SCHEMES = frozenset({"mock", "gazebo", "isaac"})

# Windows locks byte ranges and a locked range cannot be read by others, so
# the lock sits far past the pid written at the start of the file.
_WIN_LOCK_OFFSET = 1 << 30


def needs_lock(robot_uri: str) -> bool:
    """True when two servers on *robot_uri* would drive the same robot."""
    scheme = robot_uri.split("://", 1)[0].strip().lower() if "://" in robot_uri else ""
    return scheme not in IN_PROCESS_SCHEMES


def _ros_domain_id() -> str:
    """ROS_DOMAIN_ID as ROS 2 reads it: unset or empty is 0, "07" is 7."""
    value = os.environ.get("ROS_DOMAIN_ID", "").strip()
    if not value:
        return "0"
    return str(int(value)) if value.isdigit() else value


def lock_path(robot_uri: str, directory: str | Path | None = None) -> Path:
    """The lock file for *robot_uri*: one name per robot, in the temp dir.

    A ``vda5050://`` URI can name the same AGV in several ways (with or without
    the default broker, settings in another order), so there it is one name per
    broker, manufacturer and serial number. A ``ros2://`` URI's name never
    reaches a topic, so ``ros2://turtlebot4`` and ``ros2://tb4`` drive the same
    robot: there it is one name per ``ROS_DOMAIN_ID`` (unset or empty is 0, as
    in ROS 2).
    """
    key = robot_uri.strip()
    scheme, _, name = key.partition("://")
    if scheme == "vda5050":
        from apyrobo.core.vda5050_adapter import robot_key

        key = f"{scheme}://{robot_key(name)}"
    elif scheme.lower() == "ros2":
        key = f"ros2://domain={_ros_domain_id()}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    base = Path(directory) if directory is not None else Path(tempfile.gettempdir())
    return base / f"apyrobo-robot-{digest}.lock"


class RobotInUseError(Exception):
    """Another process holds the lock for this robot."""

    def __init__(self, robot_uri: str, pid: int | None, path: Path) -> None:
        self.robot_uri = robot_uri
        self.pid = pid
        self.path = path
        who = f"pid {pid}" if pid is not None else "pid unknown"
        super().__init__(f"{robot_uri} is in use by another apyrobo mcp server ({who})")


def _try_lock(handle: IO[Any]) -> bool:
    if os.name == "nt":  # pragma: no cover - exercised on Windows only
        import msvcrt

        handle.seek(_WIN_LOCK_OFFSET)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    import fcntl

    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock(handle: IO[Any]) -> None:
    if os.name == "nt":  # pragma: no cover - exercised on Windows only
        import msvcrt

        handle.seek(_WIN_LOCK_OFFSET)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return
    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _read_pid(path: Path) -> int | None:
    try:
        text = path.read_text(encoding="ascii", errors="replace").strip()
    except OSError:
        return None
    first = text.split()[0] if text else ""
    return int(first) if first.isdigit() else None


class RobotLock:
    """The lock one server holds on one robot URI.

    ``acquire`` takes it the first time and is a no-op after that; it raises
    :class:`RobotInUseError` while another process (or another ``RobotLock`` on
    the same file) holds it. The lock goes when ``release`` is called or the
    process exits.
    """

    def __init__(self, robot_uri: str, directory: str | Path | None = None) -> None:
        self.robot_uri = robot_uri
        self.path = lock_path(robot_uri, directory)
        self._handle: IO[Any] | None = None

    @property
    def held(self) -> bool:
        return self._handle is not None

    def acquire(self) -> None:
        if self._handle is not None:
            return
        try:
            handle = open(self.path, "a+", encoding="ascii")  # noqa: SIM115 - held for the server's life
        except OSError as exc:
            # Another user's server made the file: same robot, same answer.
            raise RobotInUseError(self.robot_uri, _read_pid(self.path), self.path) from exc
        if not _try_lock(handle):
            handle.close()
            raise RobotInUseError(self.robot_uri, _read_pid(self.path), self.path)
        handle.seek(0)
        handle.truncate()
        handle.write(f"{os.getpid()}\n{self.robot_uri}\n")
        handle.flush()
        self._handle = handle

    def release(self) -> None:
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            _unlock(handle)
        finally:
            handle.close()
