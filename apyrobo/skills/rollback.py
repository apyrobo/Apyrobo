"""
Rollback execution — undo committed skill steps on plan failure.

When a multi-step plan fails partway through, completed state changes are
normally left in place. For example: navigate_to succeeds (robot has moved),
pick_object fails — the robot is now at the wrong position with no object.

RollbackExecutor wraps SkillExecutor.execute_graph() and undoes committed
steps in reverse order (LIFO) when a failure occurs.

Usage:
    registry = RollbackRegistry(robot)
    rollback_exec = RollbackExecutor(executor, registry)
    result = rollback_exec.execute_graph(graph)
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Callable, Any

from apyrobo.skills.executor import SkillExecutor, SkillGraph, SkillStatus, empty_plan_result
from apyrobo.core.schemas import TaskResult, TaskStatus, RecoveryAction
from apyrobo.observability import emit_event

logger = logging.getLogger(__name__)


@dataclass
class RollbackAction:
    """An undo action for a completed skill step."""

    skill_id: str
    undo: Callable[[], None]
    description: str = ""


class RollbackRegistry:
    """
    Maps skill IDs to undo-action factories.

    Each factory receives the skill parameters and returns a Callable[[], None]
    that undoes that skill's effect.

    Built-in mappings:
    - navigate_to → robot.move(original_x, original_y) back to pre-skill position.
      If that position could not be read, the undo raises and the robot stays
      where it is.
    - pick_object → robot.gripper_open()
    - place_object → robot.gripper_close()
    - stop → no-op
    - Everything else → no-op by default

    The registry is extensible: callers can register custom undo factories.
    """

    def __init__(self, robot: Any) -> None:
        self._robot = robot
        self._factories: dict[str, Callable[[dict], Callable[[], None]]] = {}
        self._register_builtins()

    def _register_builtins(self) -> None:
        robot = self._robot

        def _navigate_to_factory(params: dict) -> Callable[[], None]:
            # Capture the robot's position RIGHT NOW (before the skill runs)
            start: tuple[float, float] | None = None
            try:
                # Some adapters add a heading: isaac_sim:// returns (x, y, theta).
                position = robot.get_position()
                x, y = float(position[0]), float(position[1])
                if math.isfinite(x) and math.isfinite(y):
                    start = (x, y)
            except Exception as e:
                logger.warning(
                    "Rollback: could not read the position before navigate_to: %s", e
                )

            def _undo() -> None:
                if start is None:
                    raise RuntimeError(
                        "the position before the move is not known, "
                        "so the robot was not sent back"
                    )
                robot.move(*start)

            return _undo

        def _pick_object_factory(params: dict) -> Callable[[], None]:
            def _undo() -> None:
                robot.gripper_open()

            return _undo

        def _place_object_factory(params: dict) -> Callable[[], None]:
            def _undo() -> None:
                robot.gripper_close()

            return _undo

        def _noop_factory(params: dict) -> Callable[[], None]:
            return lambda: None

        self._factories["navigate_to"] = _navigate_to_factory
        self._factories["pick_object"] = _pick_object_factory
        self._factories["place_object"] = _place_object_factory
        self._factories["stop"] = _noop_factory

    def register(
        self, skill_id: str, factory: Callable[[dict], Callable[[], None]]
    ) -> None:
        """Register a custom undo factory for a skill."""
        self._factories[skill_id] = factory

    def get_undo(
        self, skill_id: str, params: dict[str, Any]
    ) -> Callable[[], None]:
        """Return an undo callable for the given skill and params.

        The factory is called immediately (before the skill runs) so it can
        capture pre-execution state (e.g. current robot position). Returns a
        no-op if no factory is registered for the skill.
        """
        # Normalise suffixed skill IDs produced by the agent planner
        # (e.g. "navigate_to_0" → "navigate_to")
        base_id = skill_id
        if "_" in skill_id:
            # Strip trailing numeric suffix if present
            parts = skill_id.rsplit("_", 1)
            if parts[-1].isdigit():
                base_id = parts[0]

        factory = self._factories.get(skill_id) or self._factories.get(base_id)
        if factory is None:
            return lambda: None

        try:
            return factory(params)
        except Exception as e:
            logger.warning(
                "RollbackRegistry: factory for %r raised %s — using no-op",
                skill_id,
                e,
            )
            return lambda: None


class RollbackExecutor:
    """
    Wraps SkillExecutor to undo committed steps on plan failure.

    Tracks a rollback stack as skills complete. On failure, calls undo
    functions in reverse order (last-in, first-out).

    Safe: undo functions are called with best-effort; errors are logged
    but do not stop remaining undos. An undo that raised is not reported as
    rolled back.

    Once the robot was stopped, nothing more is undone: the robot stays where it
    is, and the remaining steps are reported as not rolled back. That holds for
    ``stop()`` and ``cancel()``, also when a skill's own code calls them (a
    learned policy stops the robot when it ends), and for the enforcer's own
    stops. A completed ``stop`` step of the plan does not count. This needs an
    executor whose robot is wrapped in a SafetyEnforcer.

    Usage:
        registry = RollbackRegistry(robot)
        rollback_exec = RollbackExecutor(executor, registry)
        result = rollback_exec.execute_graph(graph)
    """

    def __init__(
        self,
        executor: SkillExecutor,
        registry: RollbackRegistry | None = None,
    ) -> None:
        self._executor = executor
        self._registry = registry
        self._rollback_stack: list[RollbackAction] = []
        self._last_rollback: list[str] = []
        self._last_not_rolled_back: list[str] = []
        self._stop_mark: Any = None

    def execute_graph(self, graph: SkillGraph) -> TaskResult:
        """
        Execute graph with rollback on failure.

        On skill failure:
        1. Call undo functions in reverse order
        2. Emit "plan.rolled_back" event with list of rolled-back skill IDs
        3. Return TaskResult with status=FAILED. In its metadata, rolled_back is
           True only if every undo ran without an error; not_rolled_back_skills
           lists the others: they raised, or the robot was stopped before them

        A graph with no skills is FAILED too, with nothing to roll back.
        """
        self._stop_mark = self._executor._stop_mark()
        self._rollback_stack = []
        self._last_rollback = []
        self._last_not_rolled_back = []

        order = graph.get_execution_order()
        if not order:
            result = empty_plan_result()
            result.metadata = {"rolled_back": False}
            return result
        completed = 0
        recovery_actions: list[RecoveryAction] = []

        for skill in order:
            params = graph.get_parameters(skill.skill_id)

            # Capture undo callable BEFORE executing the skill so it can
            # snapshot pre-execution state (e.g. robot position)
            if self._registry is not None:
                undo_fn = self._registry.get_undo(skill.skill_id, params)
            else:
                undo_fn = lambda: None  # noqa: E731

            status = self._executor.execute_skill(skill, params)

            if status == SkillStatus.COMPLETED:
                # Push onto rollback stack only after confirmed success
                action = RollbackAction(
                    skill_id=skill.skill_id,
                    undo=undo_fn,
                    description=f"Undo {skill.skill_id}",
                )
                self._rollback_stack.append(action)
                completed += 1
                if re.fullmatch(r"stop(_\d+)?", skill.skill_id):
                    # The plan's own stop step is no reason to skip a rollback.
                    self._stop_mark = self._executor._stop_mark()
            elif status == SkillStatus.FAILED:
                if skill.retry_count > 0:
                    recovery_actions.append(RecoveryAction.RETRY)
                recovery_actions.append(RecoveryAction.ABORT)

                # Perform rollback in LIFO order
                rolled_back_ids = self._do_rollback(
                    reason=f"Skill {skill.skill_id!r} failed"
                )
                error = f"Skill {skill.skill_id!r} failed"
                if self._last_not_rolled_back and self._was_stopped():
                    error += (
                        "; the robot was stopped, so it stays where it is and "
                        "these steps were not rolled back: "
                        + ", ".join(self._last_not_rolled_back)
                    )

                return TaskResult(
                    task_name=f"graph_{len(order)}_skills",
                    status=TaskStatus.FAILED,
                    steps_completed=completed,
                    steps_total=len(order),
                    error=error,
                    recovery_actions_taken=recovery_actions,
                    metadata={
                        "rolled_back": not self._last_not_rolled_back,
                        "rolled_back_skills": rolled_back_ids,
                        "not_rolled_back_skills": list(self._last_not_rolled_back),
                    },
                )

        return TaskResult(
            task_name=f"graph_{len(order)}_skills",
            status=TaskStatus.COMPLETED,
            confidence=1.0,
            steps_completed=completed,
            steps_total=len(order),
            recovery_actions_taken=recovery_actions,
            metadata={"rolled_back": False},
        )

    def _was_stopped(self) -> bool:
        return self._executor._stop_mark() is not self._stop_mark

    def _do_rollback(self, reason: str) -> list[str]:
        """Call undo functions in LIFO order; log errors without stopping.

        Once the robot was stopped, the remaining ones are not called.
        """
        rolled_back_ids: list[str] = []
        not_rolled_back_ids: list[str] = []

        for action in reversed(self._rollback_stack):
            if self._was_stopped():
                not_rolled_back_ids.append(action.skill_id)
                logger.warning(
                    "Rollback: %r not undone, the robot was stopped", action.skill_id
                )
                continue
            try:
                action.undo()
                rolled_back_ids.append(action.skill_id)
                logger.info(
                    "Rollback: undid %r (%s)", action.skill_id, action.description
                )
            except Exception as e:
                not_rolled_back_ids.append(action.skill_id)
                logger.warning(
                    "Rollback: undo for %r raised %s — continuing",
                    action.skill_id,
                    e,
                )

        self._last_rollback = rolled_back_ids
        self._last_not_rolled_back = not_rolled_back_ids

        emit_event(
            "plan.rolled_back",
            rolled_back_skills=rolled_back_ids,
            not_rolled_back_skills=not_rolled_back_ids,
            reason=reason,
        )

        return rolled_back_ids

    @property
    def rollback_stack(self) -> list[RollbackAction]:
        """The current rollback stack (completed actions that can be undone)."""
        return list(self._rollback_stack)

    @property
    def last_rollback(self) -> list[str]:
        """Skill IDs that were rolled back in the last failed execution, in reverse order."""
        return list(self._last_rollback)
