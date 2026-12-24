"""
Skill definitions — the building blocks of robot behaviour.

A Skill is a named, reusable action with preconditions and postconditions.
Skills can be chained into a SkillGraph (directed acyclic graph) that
represents a complex task plan.
"""

from __future__ import annotations

import json
import logging
from enum import Enum
from typing import Any

from apyrobo.core.schemas import BaseModel, CapabilityType, Field

logger = logging.getLogger(__name__)


def _capability_or_custom(value: Any) -> CapabilityType:
    """Map unknown capability-type values to CUSTOM.

    capability-model.md §1: new enum values are a minor spec revision;
    consumers MUST treat unknown values as opaque rather than fail.
    """
    try:
        return CapabilityType(value)
    except ValueError:
        logger.debug("Unknown capability type %r — treating as custom", value)
        return CapabilityType.CUSTOM


class SkillStatus(str, Enum):
    """Execution state of a skill."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class Condition(BaseModel):
    """A precondition or postcondition for a skill."""
    name: str
    description: str = ""
    check_type: str = "capability"  # capability, state, sensor, speed, custom; others refuse
    parameters: dict[str, Any] = Field(default_factory=dict)


class Skill(BaseModel):
    """
    A named, reusable robot action.

    Examples: navigate_to, pick_object, deliver_package, scan_area.
    Skills are the atoms of behaviour — the skill graph chains them.
    """
    skill_id: str
    name: str
    description: str = ""
    required_capability: CapabilityType = CapabilityType.CUSTOM
    preconditions: list[Condition] = Field(default_factory=list)
    postconditions: list[Condition] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)
    timeout_seconds: float = 60.0
    retry_count: int = 0
    handler_module: str | None = None
    handler_fn: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict (JSON-compatible)."""
        return {
            "skill_id": self.skill_id,
            "name": self.name,
            "description": self.description,
            "required_capability": self.required_capability.value,
            "preconditions": [
                {"name": c.name, "description": c.description,
                 "check_type": c.check_type, "parameters": c.parameters}
                for c in self.preconditions
            ],
            "postconditions": [
                {"name": c.name, "description": c.description,
                 "check_type": c.check_type, "parameters": c.parameters}
                for c in self.postconditions
            ],
            "parameters": self.parameters,
            "timeout_seconds": self.timeout_seconds,
            "retry_count": self.retry_count,
            "handler_module": self.handler_module,
            "handler_fn": self.handler_fn,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Skill:
        """Deserialise from a plain dict."""
        return cls(
            skill_id=data["skill_id"],
            name=data["name"],
            description=data.get("description", ""),
            required_capability=_capability_or_custom(
                data.get("required_capability", "custom")
            ),
            preconditions=[Condition(**c) for c in data.get("preconditions", [])],
            postconditions=[Condition(**c) for c in data.get("postconditions", [])],
            parameters=data.get("parameters", {}),
            timeout_seconds=data.get("timeout_seconds", 60.0),
            retry_count=data.get("retry_count", 0),
            handler_module=data.get("handler_module"),
            handler_fn=data.get("handler_fn"),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> Skill:
        return cls.from_dict(json.loads(json_str))

    @classmethod
    def simple(
        cls,
        skill_id: str,
        description: str = "",
        capability: str = "custom",
        timeout: float = 60.0,
        retries: int = 0,
        **params: Any,
    ) -> Skill:
        """One-liner skill factory for quick authoring.

        Parameter types are inferred from the keyword argument values: pass a
        string to declare a string parameter, a float for a float parameter, etc.

        Example::

            pick = Skill.simple(
                "pick_cup",
                "Pick up a cup",
                capability="pick",
                object_id="",   # str parameter, default ""
                speed=0.5,      # float parameter, default 0.5
            )
        """
        name = skill_id.replace("_", " ").title()
        cap_type = CapabilityType(capability)
        return cls(
            skill_id=skill_id,
            name=name,
            description=description,
            required_capability=cap_type,
            parameters=dict(params),
            timeout_seconds=timeout,
            retry_count=retries,
        )


# ---------------------------------------------------------------------------
# Built-in skills
# ---------------------------------------------------------------------------

BUILTIN_SKILLS: dict[str, Skill] = {}


def _register_builtin(skill: Skill) -> Skill:
    BUILTIN_SKILLS[skill.skill_id] = skill
    return skill


navigate_to = _register_builtin(Skill(
    skill_id="navigate_to",
    name="Navigate To",
    description="Move the robot to a specified (x, y) position",
    required_capability=CapabilityType.NAVIGATE,
    preconditions=[
        Condition(name="robot_idle", description="Robot is not currently executing another skill"),
    ],
    postconditions=[
        Condition(name="at_position", description="Robot is within tolerance of target position",
                  parameters={"tolerance_m": 0.3}),
    ],
    # No x/y defaults: the target must come from the caller (the handler
    # refuses a missing one instead of driving to (0, 0)).
    parameters={"speed": 0.5},
))

rotate = _register_builtin(Skill(
    skill_id="rotate",
    name="Rotate",
    description="Rotate the robot in place by a given angle (radians)",
    required_capability=CapabilityType.ROTATE,
    preconditions=[
        Condition(name="robot_idle", description="Robot is not currently executing another skill"),
    ],
    # No angle default: the caller names the turn (the handler refuses a
    # missing angle_rad instead of reporting a 0 rad turn as done).
    parameters={"speed": None},
    timeout_seconds=30.0,
))

stop = _register_builtin(Skill(
    skill_id="stop",
    name="Stop",
    description="Immediately halt all robot motion",
    required_capability=CapabilityType.NAVIGATE,
    parameters={},
    timeout_seconds=5.0,
))

pick_object = _register_builtin(Skill(
    skill_id="pick_object",
    name="Pick Object",
    description=(
        "Close the gripper on whatever is in it; object_id is a label kept "
        "in the log, not used to find or check the object"
    ),
    required_capability=CapabilityType.PICK,
    preconditions=[
        Condition(name="object_detected", description="An object is within grasp range"),
        Condition(name="gripper_open", description="Gripper is not holding anything"),
    ],
    postconditions=[
        Condition(name="object_held", description="Object is securely grasped"),
    ],
    parameters={"object_id": None},
    retry_count=2,
))

place_object = _register_builtin(Skill(
    skill_id="place_object",
    name="Place Object",
    description=(
        "Open the gripper at the current position, releasing whatever it "
        "holds; object_id, if sent, is only kept in the log"
    ),
    required_capability=CapabilityType.PLACE,
    preconditions=[
        Condition(name="object_held", description="Robot is holding an object"),
    ],
    postconditions=[
        Condition(name="gripper_open", description="Object has been released"),
    ],
    # No target: it places where the robot is, so a plan shows no (0, 0) drop-off.
    parameters={},
))

report_status = _register_builtin(Skill(
    skill_id="report_status",
    name="Report Status",
    description="Report current robot status (position, battery, held objects)",
    required_capability=CapabilityType.CUSTOM,
    parameters={},
    timeout_seconds=5.0,
))

speak = _register_builtin(Skill(
    skill_id="speak",
    name="Speak",
    description="Speak a text message aloud via text-to-speech",
    required_capability=CapabilityType.SPEAK,
    parameters={"text": ""},
    timeout_seconds=30.0,
))

run_policy = _register_builtin(Skill(
    skill_id="run_policy",
    name="Run Policy",
    description=(
        "Execute a learned policy (VLA / LeRobot / any Policy-shaped object) "
        "as a bounded, safety-enforced control loop — see apyrobo.skills.policy"
    ),
    required_capability=CapabilityType.NAVIGATE,
    parameters={"policy": None, "max_duration_sec": 120.0},
    timeout_seconds=180.0,
))
