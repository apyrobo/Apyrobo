#!/usr/bin/env python3
"""
Hello Robot — the simplest complete APYROBO program.

Demonstrates:
  - Discovering a mock robot (no ROS 2 or hardware needed)
  - Querying what the robot can do
  - Executing a natural-language task with the rule-based agent
  - Reading the task result

Run from the repo root:
    python examples/01_hello_robot.py
"""

from apyrobo import Agent, Robot

# The task the rule-based agent runs. It names its places as (x, y) so the
# rule planner reads them exactly: drive to (1, 2), pick up, drive to (3, 5),
# place.
TASK = "deliver package from position 1, 2 to position 3, 5"


def main() -> None:
    # ── 1. Discover ──────────────────────────────────────────
    robot = Robot.discover("mock://turtlebot4")
    caps = robot.capabilities()

    print(f"Robot : {caps.name}")
    print(f"Skills: {[c.name for c in caps.capabilities]}")
    print(f"Speed : {caps.max_speed} m/s max")
    print()

    # ── 2. Execute a task ────────────────────────────────────
    # "rule" provider needs no API key — great for testing.
    # Swap to provider="llm", model="claude-sonnet-5-5" for a real LLM: that
    # needs pip install "apyrobo[llm]" and ANTHROPIC_API_KEY set. Without the
    # key the agent warns "LLM provider failed (...)" and plans with the rule
    # planner, so this task still completes, but no model was used.
    agent = Agent(provider="rule")

    print(f"Task: {TASK!r}")
    result = agent.execute(
        task=TASK,
        robot=robot,
        on_event=lambda e: print(f"  [{e.status.value:>10}] {e.skill_id}: {e.message}"),
    )

    # ── 3. Print result ──────────────────────────────────────
    print()
    print(f"Status : {result.status.value}")
    print(f"Steps  : {result.steps_completed}/{result.steps_total}")
    if result.error:
        print(f"Error  : {result.error}")

    pos = robot.get_position()
    print(f"Position after task: ({pos[0]:.1f}, {pos[1]:.1f})")


if __name__ == "__main__":
    main()
