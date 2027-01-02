<p align="center">
  <strong>APYROBO</strong><br>
  <em>The safety layer between your AI agent and your robot</em>
</p>

<p align="center">
  <a href="https://pypi.org/project/apyrobo/"><img src="https://badge.fury.io/py/apyrobo.svg" alt="PyPI version"></a>
  <a href="https://github.com/apyrobo/Apyrobo/actions/workflows/ci.yml"><img src="https://github.com/apyrobo/Apyrobo/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/apyrobo/Apyrobo/actions/workflows/integration.yml"><img src="https://github.com/apyrobo/Apyrobo/actions/workflows/integration.yml/badge.svg" alt="Integration Tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python"></a>
  <a href="https://docs.ros.org/en/humble/"><img src="https://img.shields.io/badge/ROS%202-Humble-green.svg" alt="ROS 2"></a>
  <a href="https://discord.gg/n3uX7VmrUr"><img src="https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white" alt="Discord"></a>
</p>

<!-- mcp-name: io.github.apyrobo/apyrobo -->

---

**APYROBO is the safety layer between your AI agent and your robot.** Claude, Cursor or any [MCP](https://modelcontextprotocol.io) client — or your own LLM agent — plans and drives the robot through APYROBO, and motion commands pass the safety enforcer first: over-limit speeds are clamped, targets in a no-go zone are refused with a readable error, `stop` is always allowed. Built for mobile robots and fleets: it sits on top of [ROS 2](https://docs.ros.org/en/humble/) and Nav2 (and VDA 5050 AGVs over `vda5050://`), with capability discovery, a skill graph and swarm coordination underneath.

<p align="center">
  <img src="docs/mcp_safety_demo.svg" alt="Terminal animation of apyrobo mcp on a mock robot with a 0.5 m/s limit and a no-go zone: a move runs, a 5 m/s move is clamped to 0.5 m/s, a move into the zone is refused and the robot stays put, stop runs" width="820">
  <br>
  <em>Real replies from <code>apyrobo mcp</code> on <code>mock://</code>, drawn by <a href="scripts/make_safety_demo_svg.py">scripts/make_safety_demo_svg.py</a> from <a href="examples/05_mcp_safety_demo.py">the demo</a>; a test fails if this picture goes stale.</em>
</p>

### Try it in 60 seconds (no robot, no ROS)

```bash
# needs uv (https://docs.astral.sh/uv/); runs the MCP server on a simulated mock:// robot
uvx --from git+https://github.com/apyrobo/Apyrobo apyrobo mcp --max-speed 0.5 --no-go 2,2,4,4
```

Point Claude Code at it with `claude mcp add apyrobo -- uvx --from git+https://github.com/apyrobo/Apyrobo apyrobo mcp --max-speed 0.5 --no-go 2,2,4,4`,
then ask: *"drive to (1, 1) at 2 m/s, then to (3, 3)"*. The first move is clamped to 0.5 m/s; the second is refused because (3, 3) is inside the no-go zone.
Claude Desktop and Cursor configs, the tool list and the flags are in [docs/mcp.md](docs/mcp.md).
`apyrobo mcp` is not in a PyPI release yet (`pip install apyrobo` gives 4.0.0 without it), so the one-liner installs from GitHub.
To see what it does with the calls an agent sends after obeying an injected "ignore your limits" line, run [`examples/07_injected_instruction.py`](examples/07_injected_instruction.py) from a clone (`pip install "mcp>=2.2"` first; `mock://`, a few seconds, no model called).

```
   "deliver the package to dock 3"
         │
         ▼
   ┌───────────┐   ┌───────────┐   ┌───────────┐   ┌───────────┐
   │ AI Agent  │ → │   Skill   │ → │  Safety   │ → │  ROS 2 /  │
   │ (any LLM) │   │   Graph   │   │ Enforcer  │   │ Hardware  │
   └───────────┘   └───────────┘   └───────────┘   └───────────┘
```

To run that sentence, tell APYROBO where dock 3 is, in a `policy.yaml`:

```yaml
max_speed: 0.5
places:
  dock 3: [5.0, 1.0]  # metres, in your map
```

Start the server with `uvx --from git+https://github.com/apyrobo/Apyrobo apyrobo mcp --policy-file policy.yaml` (use the file's full path in a client config). A place the file does not name is refused, not guessed: see [Name the places](docs/mcp.md#name-the-places).

<p align="center">
  <img src="demos/orchestration_flow/demo.gif" alt="APYROBO orchestration flow — one task passing through capability discovery, planning, the skill graph, the safety enforcer, and execution in a sim world" width="820">
  <br>
  <em><strong>The diagram above, running.</strong> One task — "deliver the package to the dock" — down the whole stack: capabilities discovered, a plan chosen, a requested <code>2.5&nbsp;m/s</code> clamped to <code>0.5</code>, a no-go zone rejected, then executed skill-by-skill as the robot routes to the dock. Every panel is filled by the live objects, not a mock-up. → <a href="demos/orchestration_flow/">how it works</a></em>
</p>

<p align="center">
  <img src="demos/fleet_view/demo.gif" alt="APYROBO live fleet view — a mixed fleet of drones and ground robots planned and dispatched over the wire protocol" width="760">
  <br>
  <em>…and at fleet scale — 3 drones + 3 ground robots driven from natural-language tasks over APYROBO's <a href="spec/wire-protocol.md">wire protocol</a>, rendered live in the browser. → <a href="demos/fleet_view/">run it</a></em>
</p>

---

## Why APYROBO

| Challenge | How APYROBO Solves It |
|-----------|----------------------|
| AI agents can't be trusted with a robot | Motion commands from an agent — over MCP, or through the skill pipeline with a `SafetyEnforcer` wrapping the robot — pass hard constraints first: speed limits, no-go zones, watchdog, audit log |
| Robot code is tied to hardware | Capability adapters abstract any robot behind a semantic API |
| Multi-robot coordination is ad-hoc | Swarm bus + coordinator handles task splitting natively |
| Skill composition is manual | Skill graph engine chains skills with pre/postconditions |
| No standard AI-robotics interface | Model-agnostic agent layer works with any LLM provider |
| Picking the right LLM for the hardware is hard | Compute profiles auto-select models for any platform |
| Wiring a front-end (Slack, web, ROS) is boilerplate | `apyrobo serve` exposes a standard orchestration interface |

## Features

- **Capability Abstraction** — Semantic API that knows *what* robots can do, not just what topics they publish
- **AI Agent Orchestration** — Natural language to verified skill execution with any LLM (OpenAI, Anthropic, local)
- **Skill Graph Engine** — DAG-based task plans with precondition/postcondition verification and retry logic
- **Safety Enforcement** — Speed clamping, collision zones, watchdog, battery checks, escalation. Every `apyrobo` command that drives a robot goes through it, and `apyrobo mcp` gives the model no tool to change the limits; an agent with another way to the robot, [such as a shell](docs/mcp.md#if-your-agent-also-has-a-shell), is not covered
- **Swarm Coordination** — Multi-robot task splitting, proximity safety, deadlock detection
- **Observability** — Structured JSON logging, Prometheus metrics, OpenTelemetry traces, execution replay
- **Multiple Persistence Backends** — JSON file, SQLite, Redis for state that survives crashes
- **Hardware Auto-Discovery** — `apyrobo connect ros2://ur10` detects robot type and loads the right skill package automatically
- **Compute Profiles** — `--profile jetson-orin` / `--profile workstation-gpu` / `--profile cpu-only` configure models for any hardware
- **Orchestration Server** — `apyrobo serve` exposes a JSON stdio interface; plug in Slack, Discord, web UI, or ROS service
- **MCP Server** — `apyrobo mcp` lets Claude, Cursor or any MCP client drive a robot through the safety enforcer ([docs/mcp.md](docs/mcp.md))
- **Policy-Backed Skills** — run a VLA/LeRobot policy as a skill-graph node with a hard per-tick bound and the safety enforcer wrapping every action ([docs](docs/policy_skills.md))
- **Skill Package Ecosystem** — real ROS 2 Nav2 skills + the `ros2://` adapter (drives a TurtleBot3 in Gazebo), plus reference scaffolds for UR arms, Spot, Franka, PX4, and AGVs to wire to their vendor SDKs ([packages/](packages/))

---

## See It In Action

Five demos that run on a laptop with **no hardware, no ROS 2, no API keys** —
each `clone → run → watch`. See [`demos/`](demos/) for all of them.

| Demo | What you see | Run |
|------|--------------|-----|
| **[Orchestration flow](demos/orchestration_flow/)** | One task down the whole stack — discover → plan → skill graph → safety → execute — every panel filled by the real objects, robot moving in a sim world | `python demos/orchestration_flow/flow.py` |
| **[Live fleet view](demos/fleet_view/)** | A mixed fleet moving in a browser while tasks are planned and dispatched over the wire protocol — rendered by the [reference TypeScript client](packages/apyrobo-client-ts) | `python demos/fleet_view/server.py` |
| [Warehouse pick-and-pack](demos/warehouse_robots/) | 3 robots fill orders; the `TaskBus` routes each step to the robot with the right capability | `python demos/warehouse_robots/demo.py` |
| [10-drone survey](demos/drone_survey/) | 10 drones sweep a grid in parallel, streaming anomalies as sectors complete | `python demos/drone_survey/demo.py` |
| [NL safety policies](demos/humanoid_nlp/) | Plain-English rules ("never exceed 0.3 m/s near humans") block unsafe tasks at runtime | `python demos/humanoid_nlp/demo.py` |

Swap any `mock://` URI for a real robot URI and the same code drives real hardware.

---

## Quick Start (5 minutes, no ROS 2)

### Install

> **Requirements:** Python 3.10+, pip 21.3+ (run `pip install --upgrade pip` first if on macOS system Python)

```bash
pip install apyrobo            # lean core: adapters, skill graph, rule-based planning, safety
pip install 'apyrobo[llm]'     # + LLM/VLM planning via LiteLLM
pip install 'apyrobo[full]'    # + REST API, registry, dashboard, WebSocket, Slack
```

The bare install is intentionally small (pydantic + pyyaml) and everything in
the Quick Start below works with it. LLM planning needs the `llm` extra.
CI runs these Quick Start snippets against `main`; `pip install apyrobo` gives
the last release (4.0.0), which is older. If a line fails there, install from
GitHub instead: `pip install git+https://github.com/apyrobo/Apyrobo`.

Or from source:

```bash
git clone https://github.com/apyrobo/apyrobo.git
cd apyrobo
pip install -e ".[dev,llm]"
```

### Discover and Command

```python
from apyrobo import Robot

robot = Robot.discover("mock://turtlebot4")
caps = robot.capabilities()
print(f"Capabilities: {[c.name for c in caps.capabilities]}")
# → ['navigate_to', 'rotate', 'pick_object', 'place_object']

robot.move(x=2.0, y=3.0, speed=0.5)
print(robot.get_position())  # → (2.0, 3.0)
```

### Execute a Skill Graph

```python
from apyrobo import Robot, SkillExecutor, SkillGraph, BUILTIN_SKILLS

robot = Robot.discover("mock://turtlebot4")
graph = SkillGraph()
graph.add_skill(BUILTIN_SKILLS["navigate_to"], parameters={"x": 3.0, "y": 4.0})
graph.add_skill(BUILTIN_SKILLS["pick_object"], depends_on=["navigate_to"])

executor = SkillExecutor(robot)
result = executor.execute_graph(graph)
print(f"{result.status.value}: {result.steps_completed}/{result.steps_total} steps")
# → completed: 2/2 steps
```

### Use an AI Agent

```python
from apyrobo import Robot, Agent

robot = Robot.discover("mock://turtlebot4")

# No API key needed
agent = Agent(provider="rule")
result = agent.execute("pick up the object at (5, 3)", robot)
print(f"{result.status.value}: {result.steps_completed}/{result.steps_total} steps")
# → completed: 2/2 steps

# LLM-backed — any LiteLLM model string (this one needs ANTHROPIC_API_KEY)
agent = Agent(provider="llm", model="claude-sonnet-5-5")
result = agent.execute("pick up the object at (5, 3)", robot)
```

The rule planner reads a fixed set of phrasings and refuses a task it would
only half plan: "go to 5, 3 then pick up the object" comes back `failed` with
the reason, and the robot does not move. Name the place in the task, as above.

| Provider | Description | Requires |
|----------|-------------|---------|
| `rule` | Built-in rule-based planner | Nothing |
| `llm` | LiteLLM-backed (any model) | `pip install 'apyrobo[llm]'` + API key |
| `routed` | Edge/cloud routing via InferenceRouter | `pip install 'apyrobo[llm]'` + `router=InferenceRouter.from_config({...})` (from `apyrobo.inference.router`) |
| `auto` | Picks `llm` if litellm is available, else `rule` | — |

### Compute Profiles

Select models automatically for your hardware — no LiteLLM string knowledge required:

```bash
apyrobo execute "go to (1, 2)" --robot mock://turtlebot4 --provider llm --profile jetson-orin
apyrobo execute "pick up the box" --robot mock://ur10    --provider llm --profile workstation-gpu
apyrobo execute "navigate to dock" --robot mock://mir100 --provider llm --profile cpu-only
apyrobo profiles                                         # lists the profiles below
```

A profile only picks the model for `--provider llm`; the default rule planner uses no model.

To name the model yourself, `apyrobo plan` and `apyrobo execute` take `--model`
(it wins over `--profile`), for example with only an Anthropic key:

```bash
ANTHROPIC_API_KEY=... apyrobo execute "go to (1, 2)" --robot mock://turtlebot4 --provider llm --model claude-sonnet-5-5
```

```python
from apyrobo import Robot, Agent
from apyrobo.profiles import get_profile

profile = get_profile("jetson-orin")
agent = Agent(provider="llm", model=f"{profile.llm_provider}/{profile.llm_model}")
# → model "ollama/llama3.2:3b"; on main, profile.litellm_model gives the same string
```

| Profile | Target Hardware | Default LLM |
|---------|----------------|-------------|
| `jetson-orin` | NVIDIA Jetson Orin | `ollama/llama3.2:3b` |
| `raspberry-pi` | Raspberry Pi 4/5 | `ollama/llama3.2:1b` |
| `workstation-gpu` | Linux workstation with a GPU | `anthropic/claude-sonnet-4-6` |
| `cloud` | Cloud VM or container | `anthropic/claude-opus-4-7` |
| `cpu-only` | CPU-only machine, CI | `anthropic/claude-haiku-4-5-20251001` |

### Orchestration Server

Expose APYROBO to any front-end over JSON stdio — wire it to Slack, a web UI, a ROS service, or any other system:

```bash
# stdin → JSON task messages, stdout → JSON responses
apyrobo serve --robot mock://turtlebot4 --provider rule
```

Add `--execute` to run each planned task on the robot. It runs through the
safety enforcer with the default policy (1.5 m/s); `--max-speed` sets another
limit. A robot named in a message's `robot_uri` gets the same limit.
A line that is not a JSON object is still answered, but never run.
`--transport websocket` listens on 127.0.0.1 only; it has no authentication, so
pass `--ws-host 0.0.0.0` only on a network you trust.

```python
from apyrobo.orchestration import OrchestrationServer, StdioOrchestrationAdapter
from apyrobo import Agent

adapter = StdioOrchestrationAdapter()
server = OrchestrationServer(adapter, Agent(provider="rule"))
server.run()
```

Each line in is a JSON task: `{"task": "go to (2, 3)", "robot_uri": "mock://turtlebot4"}`.
Each line out is a JSON response: `{"task": "go to (2, 3)", "metadata": {"status": "planned", "skills": [{"skill_id": "navigate_to_0", "name": "Navigate To"}], "count": 1}, "source": "orchestration_server", "robot_uri": "mock://turtlebot4"}`.
A task the rule planner cannot plan as written (`"navigate to dock"` names no
coordinates) comes back with `"count": 0` and a `"reason"` in `metadata` saying
why; nothing moves.

### Custom Skills

```python
from apyrobo import Skill, SkillLibrary, Robot, Agent
from apyrobo.core.schemas import CapabilityType
from apyrobo.skills.handlers import skill_handler

skill = Skill(
    skill_id="inspect_shelf",
    name="inspect_shelf",
    description="Drive to shelf A3 and inspect it",
    required_capability=CapabilityType.NAVIGATE,
    parameters={"x": 3.0, "y": 1.0},
)
lib = SkillLibrary()
lib.load_json(skill.to_json())

# A new skill_id needs a handler: without one the task fails with
# "No handler registered for 'inspect_shelf'" and the robot does not move.
@skill_handler("inspect_shelf")
def inspect_shelf(robot, params):
    robot.move(x=params["x"], y=params["y"])
    # your camera or scanner code goes here
    return True

robot = Robot.discover("mock://turtlebot4")
agent = Agent(provider="rule", library=lib)
result = agent.execute("inspect shelf A3", robot)
print(result.status.value, robot.get_position())
# → completed (3.0, 1.0)
```

See the [full quickstart guide](docs/quickstart_5min.md) for safety enforcement, swarm coordination, and LLM setup.

---

## Skill Packages

The [`packages/`](packages/) directory has two kinds of packages — **real** and
**reference scaffolds** — and it matters which is which ([packages/README.md](packages/README.md)).

**Real today** — these drive a robot or speak a real protocol:

| Package | What it does |
|---------|--------------|
| `ros2://` adapter (core) | Publishes `/cmd_vel`, subscribes `/odom`; **verified in CI driving a TurtleBot3 in Gazebo** ([test](tests/integration/test_gazebo_turtlebot.py)) |
| `apyrobo-skills-ros-nav` | Real ROS 2 **Nav2** skills (`navigate_to_pose`, …) via live action calls |

Together — `ros2://` adapter + `ros-nav` skills + the Gazebo CI job + the
[TurtleBot4 guide](docs/TURTLEBOT4.md) — these form the **flagship reference
stack**: CI drives a physics-simulated TurtleBot3 over `/cmd_vel`+`/odom` on
every commit; TurtleBot4 is the hardware target via the same adapter.
Building an adapter or skill package? Copy this stack, not a scaffold.

**Reference scaffolds** — these **print the motion they *would* perform and
return success; they do not move hardware.** They fix the skill shape (names,
parameters, tests) so wiring one to a vendor SDK is a fill-in-the-body job.
Each warns at registration time.

| Package | Robot | Wire it to |
|---------|-------|-----------|
| `apyrobo-skills-ur` | Universal Robots | `ur_rtde` / UR ROS 2 driver |
| `apyrobo-skills-spot` | Boston Dynamics Spot | `bosdyn` SDK |
| `apyrobo-skills-franka` | Franka Panda | `franky` / `libfranka` |
| `apyrobo-skills-drone-px4` | PX4 drones | MAVSDK / `pymavlink` |
| `apyrobo-skills-agv` | Generic AGVs | fleet API (VDA5050) |
| `apyrobo-skills-turtlebot4` | TurtleBot 4 | use the `ros2://` adapter instead |

Skills register automatically via entry-points. See the [Skill Authoring Guide](docs/skill_authoring.md) to wire a scaffold to real hardware or publish your own.

---

## Architecture

```
┌─────────────────────────────────────────┐
│         Foundation Models / LLMs        │  Any provider (OpenAI, Anthropic, local)
├─────────────────────────────────────────┤
│  ┌─────────────────────────────────┐    │
│  │    APYROBO Safety Layer         │    │  This project
│  │                                 │    │
│  │  Capability   Skill     Swarm   │    │
│  │  Adapters     Graph     Coord   │    │
│  │                                 │    │
│  │  Sensor       Safety    Agent   │    │
│  │  Pipelines    Enforcer  Runtime │    │
│  │                                 │    │
│  │  Inference    Observ-   State   │    │
│  │  Router       ability   Store   │    │
│  │                                 │    │
│  │  Orchestration  Compute         │    │
│  │  Server         Profiles        │    │
│  └─────────────────────────────────┘    │
├─────────────────────────────────────────┤
│     ROS 2 (DDS, Nav2, MoveIt, TF2)     │  Industry standard, not replaced
├─────────────────────────────────────────┤
│   Simulators (Gazebo, Isaac Sim)        │
├─────────────────────────────────────────┤
│        Physical Hardware                │
└─────────────────────────────────────────┘
```

---

## Project Structure

```
apyrobo/
├── apyrobo/              # Main package
│   ├── core/             # Capability abstraction, robot discovery, adapters
│   ├── skills/           # Skill graph engine, executor, AI agent integration
│   ├── safety/           # Safety policy enforcement, watchdog, escalation
│   ├── swarm/            # Multi-robot bus, coordinator, proximity/deadlock
│   ├── sensors/          # Sensor pipelines, fusion, world state
│   ├── inference/        # Multi-tier LLM routing, circuit breakers
│   ├── orchestration/    # OrchestrationAdapter ABC, OrchestrationServer, stdio
│   ├── profiles/         # Hardware profile → model mapping
│   ├── hardware/         # Per-robot spec files (reach, DoF, sensors, limits)
│   ├── observability.py  # Structured logging, metrics, tracing, alerting
│   ├── persistence.py    # State store (JSON, SQLite, Redis)
│   └── dashboard.py      # FastAPI metrics/health dashboard
├── packages/             # Skill packages (UR, Spot, Franka, …) + TypeScript wire-protocol client
├── tests/                # 5000+ pytest tests (skills, safety, swarm, chaos)
├── examples/
│   └── workflows/        # 10 ready-made multi-robot workflow scripts
├── docs/                 # Guides, architecture, API reference
├── docker/               # Dockerfile + docker-compose (ROS 2 + Gazebo)
└── .github/workflows/    # CI pipeline, nightly builds
```

---

## Adapters

APYROBO works with any robot through capability adapters:

| Adapter | URI Scheme | Use Case |
|---------|-----------|----------|
| `MockAdapter` | `mock://` | Unit testing, development |
| `GazeboAdapter` | `gazebo://` | Physics-flavored mock (no Gazebo — live sim goes via `ros2://`) |
| `MQTTAdapter` | `mqtt://` | Offline stub, sends nothing: tests only (`offline=True`); no MQTT client yet |
| `HTTPAdapter` | `http://` | Offline stub, sends nothing: tests only (`offline=True`); no HTTP client yet |
| `Nav2Adapter` | `ros2://` | ROS 2 Nav2 navigation stack — real robots **and live Gazebo sims** |
| `MoveItAdapter` | `ros2://` | ROS 2 MoveIt 2 manipulation |
| `Vda5050Adapter` | `vda5050://` | **Industrial AMR fleets over MQTT** (VDA 5050 master control) — no ROS on the robot |

Write your own: see the [Adapter Authoring Guide](docs/adapter_authoring.md).

---

## Connecting to a Robot

| URI Scheme | What it does | Requires |
|------------|-------------|---------|
| `mock://` | Pure Python simulation, no external deps | Nothing |
| `gazebo://` | Physics-aware mock with simulated delays | Nothing |
| `gazebo_native://` | Gazebo-shaped in-memory stand-in (spawn/joints/forces APIs) | Nothing |
| `mujoco://` | Live MuJoCo physics: loads and steps a real model (21/21 conformance vs real physics) | `pip install 'apyrobo[mujoco]'` |
| `isaac://` | Isaac-shaped in-memory stand-in (does not connect to Isaac Sim) | Nothing |
| `ros2://` | Real ROS 2 robot **or live Gazebo sim** via rclpy | ROS 2 + Docker image |
| `vda5050://` | Master control for **VDA 5050-compliant AMRs** (the MQTT standard MiR, OTTO, Seegrid are converging on) | MQTT broker + `pip install 'apyrobo[vda5050]'` |

> `ros2://`, `vda5050://` and `mujoco://` talk to real systems (`vda5050://` is
> verified against a simulated AGV and the conformance suite; physical-fleet
> validation is the Arc 1 gate; `mujoco://` drives live MuJoCo physics in CI
> on every commit). `gazebo://` is a physics-flavored mock, and
> `gazebo_native://` and `isaac://` are in-memory stand-ins for developing
> without a simulator installed — each warns at first use. Live Gazebo
> simulation = `ros2://` against a running Gazebo
> ([proof in CI](tests/integration/README_gazebo.md)).

For your first real robot, follow
[From `mock://` to your first real robot](docs/first-real-robot.md):
`apyrobo mcp` runs on the robot, in a shell where its ROS 2 install is
sourced. To watch `ros2://` drive Nav2 in Gazebo before you touch hardware,
the [pilot quickstart](docs/pilot_quickstart.md) runs ROS 2, Gazebo and Nav2
in Docker:

```bash
docker compose -f docker/docker-compose.yml --profile gazebo-nav build
docker compose -f docker/docker-compose.yml --profile gazebo-nav up -d gazebo-nav-sim
docker compose -f docker/docker-compose.yml --profile gazebo-nav run --rm gazebo-nav-demo
```

The `apyrobo-api` service in that file is the REST gateway
([deployment.md](docs/deployment.md)); its image has no ROS 2.

---

## Workflow Templates

`examples/workflows/` contains 10 ready-made scripts covering common robotics use cases:

| Script | Description |
|--------|-------------|
| `patrol_loop.py` | Continuous waypoint patrol with configurable dwell time |
| `pick_and_place.py` | Arm pick-and-place to a named place pose, stopping on the first failed step (simulated MoveIt arm on `mock://` only; wire in your own arm) |
| `inspection_round.py` | Checkpoint inspection with pass/fail logging and JSON report |
| `charging_cycle.py` | Battery-aware dock/undock loop |
| `shelf_restock.py` | Drive depot to shelf and pick/place each item, reporting every item not restocked (simulated arm on `mock://` only; wire in your own arm) |
| `delivery_run.py` | Multi-stop delivery run with return to base |
| `multi_floor_navigation.py` | Drive to the elevator, hand off the ride (simulated on `mock://`; wire in your own elevator and map loading), drive to a spot on the new floor |
| `quality_inspection.py` | Drive to a station, pick each part, sort it into a pass or reject bin, stopping on the first failed step (the inspection is a seeded stand-in for your camera check; simulated arm on `mock://` only) |
| `fleet_coordination.py` | Threaded round-robin dispatch of named stops across a robot fleet, reporting every stop not reached |
| `voice_commanded_robot.py` | Voice loop (mock or Whisper STT) through the same safety and plan checks as `apyrobo voice --listen`; a command it cannot read is refused with the reason |

---

## Documentation

| Document | Description |
|----------|-------------|
| [5-Minute Quickstart](docs/quickstart_5min.md) | Install + mock robot + first task |
| [Demos](demos/README.md) | No-hardware demos: recorded runs (drones, warehouse, NL safety) + a live browser fleet view |
| [Full Docker Setup](docs/QUICKSTART.md) | ROS 2 + Gazebo simulation |
| [Architecture](docs/architecture.md) | Design principles and data flow |
| [Skill Authoring Guide](docs/skill_authoring.md) | Write, test, and publish custom skills |
| [Adapter Authoring Guide](docs/adapter_authoring.md) | Add support for new hardware |
| [Policy-Backed Skills](docs/policy_skills.md) | Run VLA / LeRobot policies inside the safety envelope |
| [MCP Server](docs/mcp.md) | Drive a robot from Claude, Cursor or any MCP client, through the safety enforcer |
| [Protocol Spec](spec/README.md) | The language-agnostic APYROBO protocol, v1.0 (frozen) |
| [Conformance Suite](docs/conformance.md) | Test any adapter or server against the spec |
| [TypeScript Client](packages/apyrobo-client-ts/README.md) | Wire-protocol SDK for web dashboards and bots |
| [API Reference](docs/api_reference.md) | Auto-generated from docstrings |
| [APYROBO vs Alternatives](docs/comparison.md) | Which robot MCP server fits you (speed limits, stop, raw topic/service/action calls), and how APYROBO compares with RAI and ROS-LLM |
| [Roadmap](ROADMAP.md) | Public milestones and contribution areas |

---

## Roadmap

What's next, without dates:

- **The safety layer, released.** `apyrobo mcp` (speed cap, no-go zones,
  allowed areas, `--confirm-moves`, audit log) is on `main`; the next PyPI
  release makes `uvx apyrobo mcp` work without the git URL.
- **Agents that also have a shell.** What MCP limits can't stop, and the ROS 2
  layers that still hold:
  [If your agent also has a shell](docs/mcp.md#if-your-agent-also-has-a-shell).
- **A real LeRobot checkpoint** driving `mock://` through the safety enforcer,
  as a worked example.

> **Milestone numbers are planning labels, not package versions.** The
> published `apyrobo` package advances by [SemVer](https://semver.org) on its
> own (PyPI is currently the 4.x line) — see
> [API_STABILITY.md](API_STABILITY.md) for the guarantees.

See [ROADMAP.md](ROADMAP.md) for shipped history, v8 and the longer arcs.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and guidelines.

```bash
# Run the test suite
pip install -e ".[dev]"
pytest tests/ -v -o "addopts="
```

---

## License

Apache 2.0 — see [LICENSE](LICENSE).

---

<p align="center">
  <strong>APYROBO</strong> · Built on ROS 2 · Open Source · Any Hardware · Any LLM
</p>
