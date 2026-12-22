# Pilot Reference Stack

> Locked decisions for the APYROBO pilot stack (fixed at the v0.2
> milestone and still current). When anyone suggests "what about Spot?"
> or "what about ROS Iron?", the answer is: **not in the pilot stack**.

The stack is the one [pilot_quickstart.md](pilot_quickstart.md) walks
through and CI runs on every commit (the `gazebo-nav` Docker Compose profile).

| Decision          | Choice                                                       | Rationale                                                    |
| ----------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **Robot**         | TurtleBot4 (hardware target); CI's sim proof drives a TurtleBot3 burger via the same `ros2://` adapter | TB3 is the lighter headless-CI model; no image installs a TurtleBot4 simulator |
| **ROS version**   | Humble                                                       | `FROM ros:humble-ros-base` in `docker/Dockerfile.gazebo`     |
| **Navigation**    | Nav2 + SLAM Toolbox (live map building, no pre-built map)    | Simplest path to autonomous navigation; no map prep needed   |
| **Environment**   | Docker Compose, `gazebo-nav` profile of `docker/docker-compose.yml` | The same containers CI runs                             |
| **LLM provider**  | Rule planner (`Agent(provider="rule")`) in the demo and CI; an LLM is opt-in | Zero external dependencies for CI; opt-in LLM for demos      |
| **Safety policy** | None in the demo: it drives the robot through the agent with no `SafetyEnforcer`. Wrap the robot yourself before real hardware | A bare robot has no speed cap or zones; the `strict` preset (0.5 m/s) is one `SafetyEnforcer(robot, policy="strict")` away |

Before a real robot, add the safety layer: `SafetyEnforcer(robot,
policy="strict")` or your own policy file (see
[first-real-robot.md](first-real-robot.md)). With no policy named,
`SafetyEnforcer` and `ApyroboConfig` use the `default` preset (1.5 m/s).

## Non-goals for the pilot stack

These are explicitly out of scope for the pilot. They may appear in a later milestone.

- Alternative robots (Spot, Stretch, custom URDF)
- ROS distributions other than Humble (Iron, Jazzy, Rolling)
- Pre-built map navigation (AMCL without SLAM)
- Cloud-hosted LLM as a hard requirement
- Multi-machine swarm (single-host Docker only)

## File references

| Artifact                  | Path                                          |
| ------------------------- | --------------------------------------------- |
| Simulator image           | `docker/Dockerfile.gazebo`                    |
| Compose file              | `docker/docker-compose.yml`                   |
| Demo                      | `demos/nav2_gazebo/demo.py`                   |
| End-to-end test (CI)      | `tests/integration/test_gazebo_nav2_e2e.py`   |
| Safety enforcer           | `apyrobo/safety/enforcer.py`                  |
| Strict policy definition  | `STRICT_POLICY` in `apyrobo/safety/enforcer.py` |
| Golden task suite         | `tests/golden/golden_tasks.py`                |
| Agent entry point         | `apyrobo/skills/agent.py`                     |
