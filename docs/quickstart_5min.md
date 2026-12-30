# APYROBO — 5-Minute Quickstart

Get a mock robot running and execute your first AI-planned task — no ROS 2, no Docker, no hardware required.

---

## Install (30 seconds)

```bash
pip install apyrobo
```

Or from the repo, for the newest code (including `apyrobo mcp`):

```bash
git clone https://github.com/apyrobo/apyrobo.git
cd apyrobo
pip install -e ".[dev]"
```

---

## Step 1: Discover a Mock Robot (1 minute)

```python
from apyrobo import Robot

# No ROS 2 needed — the mock adapter simulates a TurtleBot4
robot = Robot.discover("mock://turtlebot4")

# What can it do?
caps = robot.capabilities()
print(f"Robot: {caps.name}")
print(f"Capabilities: {[c.name for c in caps.capabilities]}")
# → ['navigate_to', 'rotate', 'pick_object', 'place_object']

# Move it
robot.move(x=2.0, y=3.0, speed=0.5)
print(f"Position: {robot.get_position()}")
# → Position: (2.0, 3.0)

robot.stop()
```

---

## Step 2: Execute a Skill Graph (2 minutes)

```python
from apyrobo import Robot, SkillExecutor, SkillGraph, BUILTIN_SKILLS

robot = Robot.discover("mock://turtlebot4")

# Build a task plan: navigate → pick → navigate → place
graph = SkillGraph()
graph.add_skill(BUILTIN_SKILLS["navigate_to"],
                parameters={"x": 3.0, "y": 4.0, "speed": 0.5})
graph.add_skill(BUILTIN_SKILLS["pick_object"],
                depends_on=["navigate_to"])

# Execute with event streaming
executor = SkillExecutor(robot)
executor.on_event(lambda e: print(f"  [{e.status.value}] {e.skill_id}: {e.message}"))

result = executor.execute_graph(graph)
print(f"\nResult: {result.status.value} ({result.steps_completed}/{result.steps_total} steps)")
# → Result: completed (2/2 steps)
```

---

## Step 3: Use an AI Agent (2 minutes)

```python
from apyrobo import Robot, Agent

robot = Robot.discover("mock://turtlebot4")

# Rule-based agent (no API key needed)
agent = Agent(provider="rule")

# Natural language → skill plan → execution
result = agent.execute("pick up the object at (5, 3)", robot)
print(f"Task: {result.task_name}")
print(f"Status: {result.status}")
print(f"Steps: {result.steps_completed}/{result.steps_total}")
```

To use an LLM provider, install the extra (`pip install 'apyrobo[llm]'`):

```python
from apyrobo import Agent

# With OpenAI (requires OPENAI_API_KEY env var)
agent = Agent(provider="llm", model="gpt-6-luna")

# With Anthropic (requires ANTHROPIC_API_KEY env var)
agent = Agent(provider="llm", model="claude-sonnet-5-5")

# With any LiteLLM-supported model (Ollama needs a running Ollama server)
agent = Agent(provider="llm", model="ollama/llama3")
```

If the model call fails (no key, a wrong key, no Ollama running), the agent
prints `LLM provider failed (...)` with the error and plans with the rule
planner instead. A task the rule planner reads, like the one above, still
runs; any other task is refused with a reason that names the LLM's error.

That is the repo install. On PyPI 4.0.0 (`pip install apyrobo`), litellm
refuses both default models above because 4.0.0 sends them a temperature they
do not accept, so every plan falls back to the rule planner; and a task the
rule planner does not read is reported `completed` after a status report and
nothing else. To plan with Claude or GPT today, install from the repo.

---

## Step 4: Add Safety Enforcement

```python
from apyrobo import Robot, SafetyEnforcer, SafetyPolicy

robot = Robot.discover("mock://turtlebot4")

# Safety enforcer wraps the robot — transparent to agents
enforcer = SafetyEnforcer(robot, policy="default")

# Speed is automatically clamped
enforcer.move(x=5.0, y=5.0, speed=100.0)  # → clamped to 1.5 m/s
print(f"Interventions: {enforcer.interventions}")

# Collision zones block movement
enforcer.add_collision_zone({"x_min": 0, "x_max": 2, "y_min": 0, "y_max": 2})
try:
    enforcer.move(x=1.0, y=1.0)
except Exception as e:
    print(f"Blocked: {e}")
```

---

## Step 5: Multi-Robot Swarm

```python
from apyrobo import Robot, SwarmBus, SwarmCoordinator, Agent

# Create a swarm
bus = SwarmBus()
bus.register(Robot.discover("mock://robot_alpha"))
bus.register(Robot.discover("mock://robot_beta"))

print(f"Swarm: {bus.robot_count} robots")

# Coordinator splits tasks across robots
coordinator = SwarmCoordinator(bus)
agent = Agent(provider="rule")

result = coordinator.execute_task("deliver from (1, 1) to (5, 1)", agent)
print(f"Result: {result.status}")
```

---

## What's Next

| Goal | Guide |
|------|-------|
| Let an AI agent drive it safely (MCP) | `uvx --from git+https://github.com/apyrobo/Apyrobo apyrobo mcp selftest --max-speed 0.5 --no-go 2,2,4,4` (`apyrobo mcp` is not in PyPI 4.0.0 yet; after the repo install above, `apyrobo mcp selftest ...` works too), then [MCP server guide](mcp.md) |
| Write custom skills | [Skill Authoring Guide](skill_authoring.md) |
| Add new robot hardware | [Adapter Authoring Guide](adapter_authoring.md) |
| Run with real ROS 2 | [Simulation and ROS 2 setup](QUICKSTART.md) |
| Understand the architecture | [Architecture Overview](architecture.md) |
| API reference | [API Docs](api_reference.md) |

---

## Simulated Nav2 in Gazebo (Linux, Docker)

The same stack CI checks on every commit: a TurtleBot3 in Gazebo, Nav2 in
SLAM mode, and a natural-language task sent as a real `NavigateToPose` goal.
Gazebo Classic does not run under Docker Desktop on macOS.

```bash
# Start gzserver + robot_state_publisher + Nav2 (SLAM)
docker compose -f docker/docker-compose.yml --profile gazebo-nav up -d gazebo-nav-sim

# Run the narrated demo against it
docker compose -f docker/docker-compose.yml --profile gazebo-nav \
    run --rm gazebo-nav-demo
```

Step by step, with CI's end-to-end check: [pilot_quickstart.md](pilot_quickstart.md).
Running on a real ROS 2 robot: [QUICKSTART.md](QUICKSTART.md).
