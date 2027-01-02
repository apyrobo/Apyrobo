# APYROBO vs RAI vs ROS-LLM: Robot AI Framework Comparison

Choosing the right AI-robotics framework depends on your use case. This comparison covers the three leading open-source options as of 2025-2026.

---

## Which robot MCP server fits you

If you want a model (through MCP) to drive a robot, these are the projects we
know of that sit between the model and ROS. Each cell is what the project's own
README or code states at the commit named, read 18 November 2026
(rde-mcp-ros-2: 24 November 2026; Nav2 MCP Server and Amazing ROS 2 MCP:
30 November 2026, raw-calls column included; mjguard: 8 December 2026;
mcp-ros2: 22 December 2026, from its README and `package.xml`); "not stated"
means we could not find it there. The raw-calls column was read from each
project's tool list in its code, at the same commits, on 25 November 2026.
Open an issue if a row has gone stale.

| Project (commit read) | Robot type | ROS version | Limits outside the model | Raw topic, service or action calls | Tested where | Licence |
|---|---|---|---|---|---|---|
| APYROBO `apyrobo mcp` (this repo) | Mobile robots: `mock://`, or a ROS 2 robot through Nav2 (`ros2://`); not arms | ROS 2; CI runs Humble | Speed clamp, no-go zones (rectangles, or polygons in a `--policy-file`) and allowed areas (rectangles, or polygons in a `--policy-file`; target and route), battery floor, opt-in human confirmation per move via MCP elicitation, a stop that is always allowed, JSONL audit log; see [the MCP guide](mcp.md#what-this-does-and-doesnt-guarantee) | No: fixed tools only (`move_to`, `rotate`, `stop`, `execute_task`, and read-only ones); see [the tool list](mcp.md#tools) | `mock://` and Nav2 in Gazebo in CI; not on hardware by us | Apache-2.0 |
| [ros-mcp-server](https://github.com/robotmcp/ros-mcp-server) (476591a; PyPI `ros-mcp` 3.1.2) | Any ROS robot through rosbridge, "no changes to existing robot source code" | "ROS 2 (Jazzy, Humble, and others) and ROS 1" | None stated; the README lists permissions as a wanted contribution | Yes: `publish_once` and `publish_for_durations` to any topic, `call_service`, `send_action_goal` (`ros_mcp/tools/`) | Integration tests in CI on melodic, noetic, humble, jazzy | Apache-2.0 |
| [ros2_mcp](https://github.com/wise-vision/ros2_mcp) by WiseVision, formerly `mcp_server_ros_2` (4f287b0) | Any ROS 2 graph: topics, services, actions | Humble and Jazzy "Supported. Tests run in CI"; "ROS 1 is not supported" | A read-only mode (`ROS2_MCP_READONLY=1`) in which mutating tools are "not registered at all"; no speed, zone or confirmation limits stated; audit not stated | Yes: `ros2_topic_publish`, `ros2_service_call`, `ros2_send_action_goal`; not registered with `ROS2_MCP_READONLY=1` (`server/tool_safety.py`) | CI on `ros:jazzy-ros-base` and `ros:humble-ros-base` | MPL-2.0 |
| [BotInfo](https://github.com/botinfo-ai/botinfo) (2a5dde5; 0.1.0) | Not an MCP server itself: a policy layer in front of an existing connector | Not stated, apart from third-party benchmark rows on ROS 2 Humble | Owner-listed actions with typed bounds (out of range is "refused (never clamped)"), rate limits, longest continuous motion, optional workspace box, owner confirmation with expiry, "A stop always wins", hash-chained JSONL audit | No: one tool per action the owner lists in its policy, plus its own stop, status, wait, policy and renew tools (`botinfo/core.py`) | "simulation and mocks only. Nothing here has run on a real robot" | Apache-2.0 |
| [Principia Robotica](https://github.com/EngineerAbdullahBinZafar/principia-robotica) (6cd4984; 1.0.0) | Differential drive; quadrotor and swarm in its visualizer | A ROS 2 bridge (`/cmd_vel_raw` to `/cmd_vel`); distro not stated | A control-barrier velocity filter on the bridge path; the same filter is also an MCP tool the model calls; confirmation and audit not stated | No: its MCP tools compute filters, proofs and reports or start its visualizer; none touches ROS (`principia/server.py`, `principia/tools.py`) | Unit tests in its repo; hardware not stated | MIT |
| [armguard-mcp](https://github.com/Lynn-hh/armguard-mcp) (043187d; PyPI 0.1.1) | Robot arms, "Franka FR3 first" | ROS 2 Jazzy | Server-side YAML policy: joint limits, workspace, keep-out along the tool-tip path ("not link geometry"), speed, step, force, gripper; approval via MCP elicitation "denied by default"; software e-stop; append-only JSONL audit | No: fixed plan, execute, gripper, controller and stop tools; `camera_snapshot` subscribes to a topic you name (`src/armguard_mcp/server.py`) | Simulated FR3, and ROS 2 Jazzy "against real rclpy endpoints and a real MoveIt 2 move_group"; "not been run on a physical robot yet" | Apache-2.0 (alpha) |
| [rde-mcp-ros-2](https://github.com/ranch-hand-robotics/rde-mcp-ros-2) by Ranch Hand Robotics (a29277e; [PyPI](https://pypi.org/project/rde-mcp-ros-2/) 1.0.1) | Any ROS 2 graph: "30+ tools" for nodes, topics (including publish), services, parameters (including set), actions (including send goal), bags, launch files, lifecycle | "Humble, Iron, Jazzy, or later" | None stated; we found no speed, zone, stop, confirmation, read-only or audit option in its README or server code | Yes: `publish_to_topic`, `call_service`, `send_action_goal`, also `set_parameter`, `launch_file`, `run_package_executable` (`src/rde_mcp_ros2/server.py`) | CI builds the package and runs `twine check`; the README says "Run tests (when available)" | MIT |
| [Nav2 MCP Server](https://github.com/ajtudela/nav2_mcp_server) (7cf6321) | Mobile robots running Nav2: navigate to a pose, follow waypoints, spin, back up, drive on a heading, dock and undock, costmaps, Nav2 lifecycle | ROS 2 Jazzy (README badge; CI container `ros:jazzy-ros-base-noble`) | Back-up and drive-on-heading requests outside 0.01 to 10 m or 0.01 to 1.0 m/s are refused, and at most 100 waypoints (`config.py`); navigation speed is whatever Nav2's controller is set to; no zones, confirmation or audit stated | No: fixed Nav2 tools only, from `navigate_to_pose` to `nav2_lifecycle` (`src/nav2_mcp_server/tools.py`) | Unit tests with mocked ROS interfaces, run in CI in `ros:jazzy-ros-base-noble`; hardware not stated | Apache-2.0 |
| [Amazing ROS 2 MCP](https://github.com/proxi666/amazing-ros2-mcp) (69c7aca) | Any ROS 2 graph through native `rclpy`, no rosbridge: topics, services, actions, nodes, parameters, camera images, Nav2 goals and waypoints | ROS 2; the README's examples source Humble; supported distros not stated | `/cmd_vel` values clamped (defaults 1.0 m/s linear x, 1.5 rad/s angular z), a topic blocklist and a dry-run mode, set by editing `config.py`; all three apply to `publish_message` only, not to `call_service` or `send_action_goal` (`core/node.py`); confirmation and audit not stated | Yes: `publish_message` to any topic, `call_service`, `send_action_goal` (`src/amazing_ros2_mcp/tools/`) | No tests or CI in the repository at that commit | Apache-2.0 |
| [mjguard](https://github.com/SamKo88927/mjguard) (55f15b6; [PyPI](https://pypi.org/project/mjguard/) 0.6.0) | Robot arms with a MuJoCo model: 13 MuJoCo Menagerie presets or "your own robot.toml" | Not ROS: it ships "the MuJoCo simulator transport"; "A real arm needs a transport for its driver" | "every waypoint" checked in the model before anything moves: joint ranges, collisions, floor and obstacle clearance, self-clearance, "An optional workspace box for the tool point"; `--require-confirmation` makes every motion tool only preview until `execute`, and a `preview_sequence` of up to 10 steps is "one preview and one approval"; "Dynamics (speed, torque, payload) are not checked; the envelope is geometric"; audit not stated | No: fixed tools from `get_state` and `move_to` to `stop`, `execute` and `preview_sequence`, and no ROS (`src/mjguard/server.py`) | CI runs every preset "end to end with its own servos under gravity" in simulation; "These are simulated servos; a real arm needs its own measurement" | Apache-2.0 |

| [mcp-ros2](https://github.com/yurirocha15/mcp-ros2) (22db524; package 0.1.1) | Any ROS 2 graph: nodes, topics, services, actions, parameters, transforms, camera images; with `--allow-launch`, launch files and executables | "ROS 2 Jazzy or Lyrical"; "Humble is not supported" | `--read-only` leaves out the tools that change the system; `--allow` and `--deny` name patterns for the topics, services and actions the acting tools may touch; `--confirm` asks the user through MCP elicitation before each call that starts or changes something; its README says to "keep the robot's own safety layers (velocity limits, emergency stops) in place"; no speed or zone limits of its own; audit not stated | Yes: `publish`, `call_service`, `send_action_goal`, also `set_parameters` (`README.md` tool table) | "CI builds it and runs its tests on Jazzy and Lyrical", on Linux and Windows | Apache-2.0 |
A server with raw calls lets any text that reaches the model publish to any
topic, call any service or send any action goal the robot exposes, so check
whether yours has an allowlist or a read-only mode.

In short: for an arm on ROS 2, look at armguard-mcp; for an arm you have a
MuJoCo model of, mjguard. For full access to any topic or
service, ros-mcp-server, WiseVision's ros2_mcp, rde-mcp-ros-2, Amazing ROS 2 MCP
or mcp-ros2.
For Nav2's own actions as fixed tools, Nav2 MCP Server. For a mobile base where the model
must stay inside speed limits and zones you set, APYROBO, and you can try those
limits on `mock://` before connecting the robot.

### Not an MCP server: a coding agent with a terminal

[OpenRUA](https://github.com/terminalworld/OpenRUA) (429a0ea; PyPI `openrua`
0.33.3; Apache-2.0) takes a different route: it "connects off-the-shelf coding
agents to robots through their native ROS&nbsp;2 interfaces", so Claude Code or
Codex works in a terminal with the ROS 2 CLI and client library and writes and
runs its own programs. It is good for exploring an unfamiliar robot, reading
the ROS graph and building up programs and notes in one project. Its own
safety line: "Neither check establishes safe physical operation; the robot and
its independent safety controls need validation on your hardware." Its connect
guide says the agent "asks you for what only a person can do (power, brakes,
the vendor's web interface, the emergency stop, cables, `sudo`)". We found
no speed or workspace limit that it enforces outside the agent at that commit.
To use both, let OpenRUA explore and read the graph, and send motion through
`apyrobo mcp` from a client session with no shell on the robot's ROS 2 network. APYROBO cannot bound an
agent that has a shell: its limits apply only to moves sent through
`apyrobo mcp`.

### Not open source: MoveIt Pro's MCP server

PickNik's MoveIt Pro, a commercial product whose source is not public, has its
own [MCP server](https://docs.picknik.ai/how_to/programmatic_sdks/mcp_server/)
(docs version 10, read 8 December 2026): "This feature requires MoveIt Pro
version 10.2 or newer." It runs over local stdio, stdio over SSH, or
authenticated HTTPS; an agent can list MoveIt Pro Objectives and, in a stdio
session on the host, create and run them: "`run_objective` and `orchestrate`
can move the robot". On approval
its docs say: "Configure your AI client's tool approvals before allowing
Objective execution: clients may auto-approve calls, and the server adds no
confirmation prompt." On stopping: "`cancel_objective` is best effort, not an
emergency stop." We found no speed or zone limit stated for the MCP server
itself on that page.

### Not ROS: the OPC Foundation's OPC UA robotics MCP tools

The OPC Foundation publishes
[OPCFoundation.NetStandard.Opc.Ua.Mcp.Robotics](https://www.nuget.org/packages/OPCFoundation.NetStandard.Opc.Ua.Mcp.Robotics/)
(NuGet 2.0.3-preview.300, a prerelease; MIT; read 10 December 2026), a .NET
library of MCP tools that you embed in your own MCP server host. Through the
OPC UA Robotics client it lets an LLM agent discover OPC UA Robot Intent
controllers, read live controller state, submit intents and missions, and
take, cancel, pause, resume or retry under command authority. On refusals its
page says they "are returned with the server's exact `IntentFailureEnum` and
message", and "the MCP layer does not retry, request authority implicitly, or
reinterpret server decisions." The page states no speed, zone or
human-confirmation limit of the MCP layer itself, so its limits are whatever
the controller enforces. APYROBO differs in where the limits live: in the MCP
server, in front of a mobile base driven through Nav2 or VDA 5050. APYROBO
does not speak OPC UA.

### Not robot-specific: agent-interlock, a gate for any agent tool call

[agent-interlock](https://github.com/McMDMC/Agent-interlock) (PyPI
[`mcm-agent-interlock`](https://pypi.org/project/mcm-agent-interlock/) 1.1.0,
released 21 December 2026; read 22 December 2026 at 3b8bbf2) is a
"Deterministic gate for AI agent tool calls (MCP, ADK, ROS 2)". Each call is
checked against a declared policy (parameter ranges, enums and patterns,
keep-out boxes, rate limits, operator approval) and gets one of four
verdicts: allow, deny, hold (needs a human) or lockout. An E-stop latch
blocks every actuating tool until a named operator resets it, and every
decision goes into a SHA-256 hash-chained audit log. It runs as a Python
library, as an MCP proxy in front of a stdio or HTTP MCP server, and on
ROS 2 as a node that forwards what the policy allows from `/agent/cmd_vel`
to `/cmd_vel` and from `/agent/navigate_to_pose` to `/navigate_to_pose`.
1.1.0 adds conditions on the machine state read from OPC UA signals (a wire
break, an old value or a stalled PLC life counter is a refusal),
`interlock faults`, which "breaks them one by one" to show which single
broken sensor would let a call through, and approvals through the MCP
gateways that cover "one exact call and one attempt". 1.0.2 refuses `NaN`
and infinite values for every numeric parameter and sends the zero velocity
and cancels on Ctrl-C and SIGTERM before the ROS 2 node ends. Its own line:
"Not a safety component." Its keep-out path check is "a plausibility check,
not path supervision", and a Nav2 goal outside the envelope is rejected when
it is sent. APYROBO differs on a Nav2 base: with zones set it asks Nav2 for
its route and refuses one that enters a zone, `--check-zones-during-move`
also stops a move when the odometry position enters a zone, `plan_task`
checks a plan without moving, and `mock://` runs with no ROS.
agent-interlock gates tools of any kind, reads machine signals, locks out an
agent after repeated violations and keeps an E-stop latched until a named
operator resets it; APYROBO stops a move but latches nothing, has no
lockout and does not speak OPC UA.

---

## TL;DR

| Feature | APYROBO | RAI (Robotec) | ROS-LLM |
|---------|---------|---------------|---------|
| **Focus** | Safety layer between AI agents and robots | Conversational robot AI | LLM-to-ROS bridge |
| **ROS 2 Relationship** | Builds on top (not replacing) | Tightly integrated | Direct bridge |
| **LLM Providers** | Any (via LiteLLM) | OpenAI, Anthropic | OpenAI mainly |
| **Safety Enforcement** | Built-in, framework-level | Limited | None |
| **Multi-Robot** | First-class swarm module | No | No |
| **Skill System** | DAG-based graph engine | Action-based | Function calling |
| **Hardware Agnostic** | Yes (adapter pattern) | ROS 2 robots | ROS 2 robots |
| **Observability** | Prometheus, OTel, replay | Logging | Logging |
| **State Persistence** | JSON / SQLite / Redis | No | No |
| **License** | Apache 2.0 | Apache 2.0 | MIT |

---

## Detailed Comparison

### 1. Architecture Philosophy

**APYROBO** is a *semantic intelligence layer*. It doesn't replace ROS 2 — it adds capability abstraction, skill composition, safety enforcement, and swarm coordination above the ROS 2 middleware. The core insight: LLMs need a structured runtime to act safely in the physical world.

**RAI** (by Robotec.AI) is a *conversational AI framework for ROS 2*. It focuses on natural language interaction with robots, using ROS 2 actions and services as the execution backend. RAI is tightly coupled to ROS 2 and uses a conversational agent pattern.

**ROS-LLM** is a *direct bridge* from LLM function calls to ROS 2 topics and services. It's lightweight and focused on the "LLM calls a ROS action" pattern without additional orchestration.

### 2. Safety

| Aspect | APYROBO | RAI | ROS-LLM |
|--------|---------|-----|---------|
| Speed clamping | Yes (per-policy) | No | No |
| Collision zones | Yes (static + dynamic) | No | No |
| Watchdog (odometry check) | Yes (SF-05) | No | No |
| Battery awareness | Yes (SF-10) | No | No |
| Human proximity | Yes (SF-02) | No | No |
| Escalation workflow | Yes (SF-03) | No | No |
| Policy hot-swap | Yes (SF-11) | No | No |
| Formal verification export | Yes (TLA+, UPPAAL) | No | No |

APYROBO treats safety as infrastructure. Every `apyrobo` command that drives a robot, `apyrobo mcp` included, sends its moves through the `SafetyEnforcer`, and the MCP server gives the model no tool to change the limits. So a move an LLM got wrong is clamped or refused when it breaks a limit you set.

Two things are not covered. An agent with another way to the robot, such as a shell where it can publish to ROS 2 topics, does not go through APYROBO at all: see [If your agent also has a shell](mcp.md#if-your-agent-also-has-a-shell). And in your own Python code, limits apply only when you wrap the robot in a `SafetyEnforcer` and pass that on.

### 3. Skill Composition

**APYROBO** uses a **Directed Acyclic Graph (DAG)** of skills with preconditions, postconditions, timeouts, and retry logic. Skills can be chained into complex plans with parallel execution layers. The executor handles state flow between skills automatically.

**RAI** uses ROS 2 actions directly. Tasks are expressed as natural language and mapped to individual actions. There's no built-in skill composition or dependency tracking.

**ROS-LLM** uses function calling to invoke ROS services/actions. Each call is independent — there's no skill graph or composition engine.

### 4. Multi-Robot Support

| Feature | APYROBO | RAI | ROS-LLM |
|---------|---------|-----|---------|
| Multi-robot messaging | SwarmBus | No | No |
| Task splitting | SwarmCoordinator | No | No |
| Capability-based assignment | Yes | No | No |
| Failure reassignment | Yes | No | No |
| Proximity safety | Yes | No | No |
| Deadlock detection | Yes | No | No |

APYROBO is **swarm-first**. The `SwarmCoordinator` splits tasks across robots based on capabilities, redistributes on failure, and monitors proximity/deadlock.

### 5. LLM Integration

**APYROBO** is model-agnostic via LiteLLM:
- OpenAI (GPT)
- Anthropic (Claude)
- Local models (Ollama, vLLM)
- Multi-tier routing with circuit breakers
- Plan caching and token budgets
- Built-in rule-based provider (no API key needed)

**RAI** supports OpenAI and Anthropic directly with its own agent framework.

**ROS-LLM** primarily targets OpenAI's function calling API.

### 6. Observability

| Feature | APYROBO | RAI | ROS-LLM |
|---------|---------|-----|---------|
| Structured JSON logging | Yes | Basic | No |
| Trace context (correlation IDs) | Yes (OB-03) | No | No |
| Prometheus metrics | Yes (OB-02) | No | No |
| OpenTelemetry export | Yes (OB-08) | No | No |
| Execution replay | Yes (OB-10) | No | No |
| Health dashboard | Yes (OB-04) | No | No |
| Alerting | Yes (OB-11) | No | No |
| Time-series storage | Yes (OB-12) | No | No |

### 7. State Persistence

APYROBO provides three storage backends:
- **JSON file** — simple, inspectable, no dependencies
- **SQLite** — concurrent access, production use
- **Redis** — distributed deployments, shared state

RAI and ROS-LLM have no built-in state persistence.

### 8. Robot MCP servers

APYROBO also runs as an MCP server (`apyrobo mcp`), so a model in Claude
Desktop, Claude Code or another MCP client can drive a robot through the same
`SafetyEnforcer`. It is not the only robot MCP server with safety limits:
[armguard-mcp](https://github.com/Lynn-hh/armguard-mcp)
([PyPI](https://pypi.org/project/armguard-mcp/)) is a safety-first MCP server
for ROS 2 robot arms (Jazzy, MoveIt 2, Franka FR3), with joint, workspace and
keep-out envelopes, speed caps, human approval through MCP elicitation, an
e-stop and an audit log. It is Apache-2.0 and, by its own README, alpha and not
yet run on hardware.

The two cover different robots: armguard-mcp guards manipulators; APYROBO
guards mobile robots (`mock://`, or ROS 2 with Nav2 through `ros2://`). For a
robot arm, use armguard-mcp. For a mobile base or a fleet where the model must
stay inside speed limits and no-go zones you set, use APYROBO. The
[MCP guide](mcp.md#how-apyrobo-fits-with-other-robot-mcp-servers) compares
these and other robot MCP servers side by side.

A gateway is a different layer and works alongside APYROBO rather than
instead of it. [Governing an LLM-Driven Robot Fleet with
agentgateway](https://webofmike.com/llm-robot-fleet-agentgateway/) (Mike
Moore) puts agentgateway between the model and the robots' MCP servers: it
allows or denies whole MCP tools per robot identity, denies by default, uses
CEL rules and keeps an audit log, shown on a simulated fleet without ROS. It
does not check a tool's arguments. APYROBO checks the arguments of the tools
it allows (speed against `--max-speed`, targets against no-go zones). We have
not tested the two together.

A monitor on the ROS side is another layer that can sit next to APYROBO.
[ROSMonitoring](https://arxiv.org/pdf/2611.22407) (Giacomo Paltrinieri and
Angelo Ferrando, FMAS 2026; paper read 15 December 2026, its code not read)
generates monitor nodes for ROS 2 actions, and its launch files "remap the
selected client and server traffic through the generated monitor." "Before a
goal reaches the server, the monitor can reject it directly"; once the server
has accepted the goal, the monitor requests a cancel instead. Its example
configuration names Nav2's `NavigateToPose`, and its case study, a mobile base
with an arm, is in simulation (ROS 2 Jazzy, Gazebo Harmonic): navigation is
allowed only while the arm is in one of two set positions. It checks the
action traffic you route through it against properties you write; APYROBO
checks the moves an agent asks for over MCP against speed limits, zones and
allowed areas. We have not tested the two together.

A gate on the velocity command sits one layer further down, between Nav2 and
the wheels. [qerra_core](https://index.ros.org/p/qerra_core/) (2.5.0 on
index.ros.org for Jazzy, Apache-2.0; package page read 23 December 2026, its
code not read) describes itself as a "Supervisory Gate (Layer 1A) and
Human-State Reflex (Layer 1B) ROS 2 safety wrapper". Its launch file remaps
`cmd_vel_in` and `cmd_vel_out`, and the node also reads odometry and a laser
scan. Its page says a "watchdog liveness (150 ms)" trips the gate closed, and
that it still needs "an independent downstream command timeout or hardware
safety function". Its own line: "It is not a certified safety system, it has
not been tested on hardware". It checks every velocity command a planner
sends; APYROBO checks the moves an agent asks for over MCP before a Nav2 goal
is sent. The two can stack: APYROBO in front of the agent, a gate like this
behind Nav2. We have not tested the two together.

The closest published peer to `apyrobo mcp` puts the check in the agent's
ROS 2 layer. [ROSClaw](https://arxiv.org/abs/2603.26997) (Irvin Steve Cardenas
and others, arXiv, March 2026; abstract read 2 January 2027, its code not read)
connects the OpenClaw agent runtime to ROS 2 with capability discovery,
"pre-execution action validation within a configurable safety envelope" and
audit logging. Its abstract reports runs on "three platforms (wheeled,
quadruped, humanoid)" with four foundation-model backends, and up to 4.8x
differences between models in how often they propose an out-of-policy action.
It validates actions for agents on the OpenClaw runtime; APYROBO checks the
moves any MCP client asks for against speed limits, zones and allowed areas.
We have not run ROSClaw.

---

## When to Use Each

### Use APYROBO when:
- You need **safety enforcement** for real-world deployment
- You're building a **multi-robot system**
- You want **model-agnostic LLM** support (swap providers freely)
- You need **production observability** (metrics, traces, alerts)
- You're building a **skill-based system** with complex task composition
- You need **crash recovery** (state persistence)

### Use RAI when:
- You want a **conversational interface** to a single ROS 2 robot
- Your robot tasks are **simple and sequential**
- You're already deeply invested in the **ROS 2 action/service** pattern
- You prefer a **tightly integrated** ROS 2 solution

### Use ROS-LLM when:
- You want the **simplest possible** LLM-to-ROS bridge
- Your use case is **prototyping** or **research**
- You only need **one LLM provider** (OpenAI)
- You don't need safety, swarm, or production features

---

## Migration Path

### From RAI to APYROBO

1. Replace RAI agent with `Agent(provider="llm")`
2. Convert ROS 2 actions to APYROBO skills
3. Add safety policies
4. Optionally add swarm coordination

### From ROS-LLM to APYROBO

1. Replace function call handlers with skill definitions
2. Use `CapabilityAdapter` to wrap your ROS 2 nodes
3. Build skill graphs for complex tasks
4. Add `SafetyEnforcer` wrapper

---

## Links

- **APYROBO**: [github.com/apyrobo/apyrobo](https://github.com/apyrobo/apyrobo)
- **RAI**: [github.com/RobotecAI/rai](https://github.com/RobotecAI/rai)
- **ROS-LLM**: [github.com/autonohm/ros_llm](https://github.com/autonohm/ros_llm)
- **armguard-mcp**: [github.com/Lynn-hh/armguard-mcp](https://github.com/Lynn-hh/armguard-mcp)
- **agentgateway fleet post**: [webofmike.com/llm-robot-fleet-agentgateway](https://webofmike.com/llm-robot-fleet-agentgateway/)
- **ROSMonitoring**: [paper](https://arxiv.org/pdf/2611.22407), [code (ros2 branch)](https://github.com/GiacomoPaltrinieri/ROSMonitoring/tree/ros2)
- **qerra_core**: [index.ros.org/p/qerra_core](https://index.ros.org/p/qerra_core/)
- **ROSClaw**: [paper (arXiv 2603.26997)](https://arxiv.org/abs/2603.26997)
