"""
Built-in skill handlers — the 6 core handlers that ship with APYROBO.

These are auto-registered on import via the @skill_handler decorator.
"""

from __future__ import annotations

import logging
import math
from typing import Any

from apyrobo.skills.handlers import skill_handler

logger = logging.getLogger(__name__)


def _target_coordinate(params: dict[str, Any], key: str) -> float:
    """Return params[key] as a float, or raise ValueError naming the key."""
    if params.get(key) is None:
        raise ValueError(
            f"navigate_to needs a target: {key!r} is missing "
            "(pass both x and y; the robot did not move)"
        )
    value = params[key]
    not_a_number = ValueError(
        f"navigate_to {key!r} must be a finite number, got {value!r} "
        "(the robot did not move)"
    )
    if isinstance(value, bool):
        raise not_a_number
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise not_a_number from None
    if not math.isfinite(number):
        raise not_a_number
    return number


def _skill_speed(skill: str, params: dict[str, Any]) -> float | None:
    """Return params['speed'] as a float, None when absent, or raise ValueError.

    A bool used to pass as a number (``true`` drove at 1.0) and a word raised
    a bare float() error; both are refused here, naming the skill.
    """
    value = params.get("speed")
    if value is None:
        return None
    not_a_number = ValueError(
        f"{skill} 'speed' must be a finite number, got {value!r} "
        "(the robot did not move)"
    )
    if isinstance(value, bool):
        raise not_a_number
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise not_a_number from None
    if not math.isfinite(number):
        raise not_a_number
    return number


@skill_handler("navigate_to")
def _navigate_to(robot: Any, params: dict[str, Any]) -> bool:
    # No default target: a navigate_to without x or y is refused before the
    # robot moves, instead of driving to a made-up (0, 0).
    x = _target_coordinate(params, "x")
    y = _target_coordinate(params, "y")
    speed = _skill_speed("navigate_to", params)
    robot.move(x=x, y=y, speed=speed)
    return True


def _rotation_angle(params: dict[str, Any]) -> float:
    """Return params['angle_rad'] as a float, or raise ValueError saying why."""
    value = params.get("angle_rad")
    if value is None:
        given = ", ".join(sorted(k for k in params if k not in ("angle_rad", "speed")))
        hint = f" (got {given})" if given else ""
        raise ValueError(
            f"rotate needs an angle: 'angle_rad' is missing{hint}; pass the "
            "turn in radians, e.g. {\"angle_rad\": 1.57} (the robot did not move)"
        )
    not_a_number = ValueError(
        f"rotate 'angle_rad' must be a finite number, got {value!r} "
        "(the robot did not move)"
    )
    if isinstance(value, bool):
        raise not_a_number
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise not_a_number from None
    if not math.isfinite(number):
        raise not_a_number
    return number


@skill_handler("rotate")
def _rotate(robot: Any, params: dict[str, Any]) -> bool:
    # No default angle: a rotate without angle_rad (for example a misspelled
    # "angle") is refused instead of reporting success for a 0 rad turn.
    angle = _rotation_angle(params)
    speed = _skill_speed("rotate", params)
    robot.rotate(angle_rad=angle, speed=speed)
    return True


@skill_handler("stop")
def _stop(robot: Any, params: dict[str, Any]) -> bool:
    robot.stop()
    return True


@skill_handler("pick_object")
def _pick_object(robot: Any, params: dict[str, Any]) -> bool:
    # object_id is a label for the log only: nothing here finds or checks the
    # object, so the gripper closes on whatever is in it.
    result = robot.gripper_close()
    logger.info(
        "pick_object object_id=%r → gripper_close=%s",
        params.get("object_id"), result,
    )
    return result


@skill_handler("place_object")
def _place_object(robot: Any, params: dict[str, Any]) -> bool:
    # Opens the gripper where the robot is; object_id, if sent, is only logged.
    result = robot.gripper_open()
    logger.info(
        "place_object object_id=%r → gripper_open=%s",
        params.get("object_id"), result,
    )
    return result


@skill_handler("report_status")
def _report_status(robot: Any, params: dict[str, Any]) -> bool:
    caps = robot.capabilities()
    logger.info(
        "Status: robot=%s capabilities=%d sensors=%d",
        caps.name, len(caps.capabilities), len(caps.sensors),
    )
    return True


@skill_handler("speak")
def _speak(robot: Any, params: dict[str, Any]) -> bool:
    """VC-01: Dispatch speak to a VoiceAdapter if available."""
    text = params.get("text")
    if text is None or (isinstance(text, str) and not text.strip()):
        # Refused with the reason instead of returning False, so the caller
        # (test-skill, the executor's failure reason) can say what is missing.
        raise ValueError(
            "speak needs something to say: 'text' is missing or blank; pass "
            "it, e.g. {\"text\": \"hello\"} (nothing was said)"
        )
    # Try robot's voice adapter if attached
    adapter = getattr(robot, "_voice_adapter", None)
    if adapter is not None:
        adapter.speak(text)
        return True
    logger.info("speak handler: no voice adapter, text=%r", text)
    return True


@skill_handler("run_policy")
def _run_policy(robot: Any, params: dict[str, Any]) -> bool:
    """Run a learned policy as a bounded control loop (apyrobo.skills.policy)."""
    from apyrobo.skills.policy import PolicyRunner

    policy = params.get("policy")
    if policy is None:
        raise ValueError(
            "run_policy needs a policy: 'policy' is missing; pass an object "
            "with select_action(observation) from Python, e.g. "
            "graph.add_skill(BUILTIN_SKILLS[\"run_policy\"], "
            "parameters={\"policy\": my_policy}) (the robot did not move)"
        )
    runner_keys = (
        "hz", "max_duration_sec", "max_steps", "max_step_m",
        "speed", "success", "observe", "real_time",
    )
    kwargs = {k: params[k] for k in runner_keys if k in params}
    result = PolicyRunner(policy, robot, **kwargs).run()
    return result.success
