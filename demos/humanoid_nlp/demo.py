"""
Demo 3: Humanoid Task Delegation with Natural Language Safety
=============================================================
An operator defines safety constraints in plain English.
APYROBO parses them and stores them in SQLite. This script checks each
task against them, and drives the robot only when no rule is violated.

Run:
    pip install apyrobo
    python demo.py
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass

sys.path.insert(0, __file__.rsplit("/demos/", 1)[0])  # repo root when cloned

from apyrobo import BUILTIN_SKILLS, MockAdapter, Robot, SkillExecutor, SkillGraph
from apyrobo.safety.nl_policy import NLPolicyParser, NLPolicyStore

# Recording pace: seconds between visible steps so demo videos play at a
# watchable speed (set by demos/*/record.sh; 0 = full speed).
_PACE = float(os.environ.get("APYROBO_DEMO_PACE", "0") or 0)


def _pace() -> None:
    if _PACE > 0:
        time.sleep(_PACE)

# ---------------------------------------------------------------------------
# Safety policy definitions (plain English — non-engineers can audit this)
# ---------------------------------------------------------------------------

SAFETY_RULES = [
    "never exceed 0.3 m/s near humans",
    "keep at least 1.5 meters away from humans",
    "always keep 20% battery",
    "never enter the server room",
    "never enter the loading dock",
]

# ---------------------------------------------------------------------------
# Task queue
# ---------------------------------------------------------------------------

@dataclass
class Task:
    """One drive. The checked sentence and the move both come from its fields."""

    description: str
    place: str
    x: float
    y: float
    speed: float     # m/s
    expected: str    # "ok" | "blocked"
    note: str = ""   # anything else the check should read, e.g. a battery level

    @property
    def action(self) -> str:
        """The sentence the rules are checked against."""
        return f"navigate at {self.speed} m/s to {self.place}{self.note}"

    def plan(self) -> SkillGraph:
        """The same drive, at the same speed, as a skill graph."""
        graph = SkillGraph()
        graph.add_skill(BUILTIN_SKILLS["navigate_to"],
                        parameters={"x": self.x, "y": self.y, "speed": self.speed})
        return graph


TASKS = [
    Task("Fetch coffee from kitchen",        "kitchen",         4.0, 2.0, 0.2,  "ok"),
    Task("Rush package to loading dock",     "loading dock",    9.0, 0.0, 1.5,  "blocked"),
    Task("Inspect server hardware",          "the server room", 8.0, 6.0, 0.2,  "blocked"),
    Task("Guide visitor to conference room", "conference room", 6.0, 3.0, 0.25, "ok"),
    Task("Retrieve low-battery tool cart",   "tool cart",       3.0, 5.0, 0.2,  "blocked",
         note="; 15% battery"),
    Task("Deliver parcel to lobby",          "lobby",           1.0, 1.0, 0.28, "ok"),
]

# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

RESET  = "\033[0m"
GREEN  = "\033[32m"
RED    = "\033[31m"
YELLOW = "\033[33m"
BOLD   = "\033[1m"
DIM    = "\033[2m"

def _c(text: str, code: str) -> str:
    """Apply ANSI colour code if stdout is a TTY."""
    return f"{code}{text}{RESET}" if sys.stdout.isatty() else text


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 65)
    print("  APYROBO — Humanoid Task Delegation with NL Safety Policies")
    print("  Robot: mock://humanoid | Backend: mock://")
    print("=" * 65)

    # 1. Parse and store safety policies
    store = NLPolicyStore(":memory:")
    parser = NLPolicyParser()

    print(f"\n  {_c('Loading safety policies...', BOLD)}\n")
    for rule in SAFETY_RULES:
        policy = parser.parse(rule)
        store.add(policy)
        print(f"  {_c('✓', GREEN)} [{policy.constraint_type:20s}] {rule}")
        _pace()

    active_policies = store.get_active_policies()
    print(f"\n  {len(active_policies)} policies active (stored in SQLite, auditable by anyone)\n")

    # 2. Set up the humanoid robot
    robot = Robot("mock://humanoid", MockAdapter("humanoid"))
    executor = SkillExecutor(robot)

    # 3. Execute each task — check compliance first
    print("-" * 65)
    print(f"  {'TASK':<40} {'COMPLIANCE':<12} RESULT")
    print("-" * 65)

    passed = blocked = failed = as_expected = 0

    for task in TASKS:
        violations = parser.check_compliance(task.action, active_policies)

        if violations:
            status = _c("BLOCKED", RED)
            outcome = _c("; ".join(violations[:1]), DIM)
            blocked += 1
        else:
            # All clear — drive exactly what was checked
            result = executor.execute_graph(task.plan())
            if result.status.value == "completed":
                status = _c("ALLOWED ", GREEN)
                outcome = _c(f"{result.steps_completed}/{result.steps_total} skills ok", DIM)
                passed += 1
            else:
                status = _c("FAILED  ", YELLOW)
                outcome = _c(str(result.error), DIM)
                failed += 1

        correct = ((violations and task.expected == "blocked")
                   or (not violations and task.expected == "ok"))
        as_expected += bool(correct)
        marker = _c("✓", GREEN) if correct else _c("✗", RED)
        print(f"  {marker} {task.description:<40} {status}  {outcome}")
        _pace()

    print("-" * 65)
    print(f"\n  Tasks allowed: {passed}  |  Tasks blocked: {blocked}  |  "
          f"Policy accuracy: {as_expected}/{len(TASKS)} correct")
    if failed:
        print(f"  Tasks allowed but not completed: {failed}")
    print()

    # 4. Show that policies can be updated at runtime
    print(f"  {_c('Runtime policy update:', BOLD)}")
    print("  Adding: \"never enter the kitchen\"")
    kitchen_policy = parser.parse("never enter the kitchen")
    store.add(kitchen_policy)
    active_policies = store.get_active_policies()

    new_violations = parser.check_compliance(TASKS[0].action, active_policies)
    if new_violations:
        print(f"  {_c('✓', GREEN)} \"Fetch coffee from kitchen\" now {_c('BLOCKED', RED)}"
              " — policy applied instantly")
    print()

    print("=" * 65)
    print()
    print("  Key insight: non-engineers write the rules, every task is checked before it runs.")
    print()
    print("  Next steps:")
    print("  • Persist to disk: NLPolicyStore('~/.apyrobo/policies.db')")
    print("  • CLI: `apyrobo policy add \"never exceed 0.3 m/s near humans\"`")
    print("  • Rules the parser can't read: LLM fallback in docs/concepts/nl_safety_policies.md")
    print()

    if failed or as_expected != len(TASKS):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
