# API Reference

Reference for the main parts of the APYROBO public API, written by hand. For every class and function, build the docs from the docstrings (see [Generating Full API Docs](#generating-full-api-docs)). For guides and tutorials, see the [docs index](../README.md#documentation).

---

## Core

### `Robot`

```python
from apyrobo import Robot
```

| Method | Signature | Description |
|--------|-----------|-------------|
| `discover()` | `(uri: str) -> Robot` | Discover a robot from a URI (`mock://`, `gazebo://`, `mqtt://`, `http://`) |
| `capabilities()` | `(refresh: bool = False) -> RobotCapability` | Get semantic capabilities (cached) |
| `move()` | `(x: float, y: float, speed: float = None) -> None` | Navigate to position |
| `stop()` | `() -> None` | Emergency stop |
| `rotate()` | `(angle_rad: float, speed: float = None) -> None` | Rotate in place |
| `cancel()` | `() -> None` | Cancel navigation goal |
| `gripper_open()` | `() -> bool` | Open gripper |
| `gripper_close()` | `() -> bool` | Close gripper |
| `get_position()` | `() -> tuple[float, float]` | Current (x, y) |
| `get_position_age()` | `() -> float \| None` | Seconds since the robot last reported its position; `None` if the adapter cannot tell (only `ros2://` can) |
| `get_orientation()` | `() -> float` | Heading in radians |
| `get_health()` | `() -> dict[str, Any]` | Diagnostic info |
| `connect()` | `() -> None` | Establish connection |
| `disconnect()` | `() -> None` | Clean disconnect |

**Properties:** `robot_id: str`, `is_connected: bool`, `state: AdapterState`

---

### `RobotCapability`

```python
from apyrobo.core.schemas import RobotCapability
```

| Field | Type | Description |
|-------|------|-------------|
| `robot_id` | `str` | Unique identifier |
| `name` | `str` | Human-readable name |
| `capabilities` | `list[Capability]` | What the robot can do |
| `sensors` | `list[SensorInfo]` | Available sensors |
| `max_speed` | `float` | Maximum speed (m/s) |
| `workspace` | `dict` | Operating area bounds |

---

## Skills

### `Skill`

```python
from apyrobo import Skill, BUILTIN_SKILLS
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `skill_id` | `str` | required | Unique identifier |
| `name` | `str` | required | Human-readable name |
| `description` | `str` | `""` | What the skill does |
| `required_capability` | `CapabilityType` | `CUSTOM` | Robot capability needed |
| `preconditions` | `list[Condition]` | `[]` | Must be true before execution |
| `postconditions` | `list[Condition]` | `[]` | Become true after execution |
| `parameters` | `dict[str, Any]` | `{}` | Runtime configuration |
| `timeout_seconds` | `float` | `60.0` | Max execution time |
| `retry_count` | `int` | `0` | Retries on failure |

**Methods:** `to_dict()`, `from_dict()`, `to_json()`, `from_json()`

**Built-in skills:** `navigate_to`, `rotate`, `stop`, `pick_object`, `place_object`, `report_status`, `speak`, `run_policy`

---

### `SkillGraph`

```python
from apyrobo import SkillGraph
```

| Method | Signature | Description |
|--------|-----------|-------------|
| `add_skill()` | `(skill, depends_on=[], parameters={})` | Add a skill node |
| `get_execution_order()` | `() -> list[Skill]` | Topological sort |
| `get_execution_layers()` | `() -> list[list[Skill]]` | Parallel grouping |
| `get_parameters()` | `(skill_id: str) -> dict` | Runtime parameters |
| `__len__()` | `() -> int` | Number of skills |

---

### `SkillExecutor`

```python
from apyrobo import SkillExecutor
```

| Method | Signature | Description |
|--------|-----------|-------------|
| `execute_graph()` | `(graph, parallel=False, trace_id=None) -> TaskResult` | Execute full graph |
| `execute_skill()` | `(skill, parameters=None) -> SkillStatus` | Execute single skill |
| `on_event()` | `(listener: Callable) -> None` | Register event callback |
| `check_preconditions()` | `(skill, robot) -> tuple[bool, str]` | Check skill preconditions |

**Properties:** `state: ExecutionState`

---

### `Agent`

```python
from apyrobo import Agent
```

| Method | Signature | Description |
|--------|-----------|-------------|
| `__init__()` | `(provider="auto", **kwargs)` | Create an agent; `kwargs` go to the provider (for example `model=`) |
| `plan()` | `(task: str, robot: Robot, urgency=None, *, check=True) -> SkillGraph` | Plan a task |
| `execute()` | `(task, robot, on_event=None, parallel=False, urgency=None, ...) -> TaskResult` | Plan + execute |

**Providers:** `"auto"` (the default: `"llm"` when litellm is installed, else `"rule"`), `"rule"` (no API key), `"llm"` (any LiteLLM model; `model=` picks it, default `gpt-6-luna`), `"tool_calling"` (function calling), `"multi_turn"` (clarification; `inner_provider=` picks the planner it wraps, default `"rule"`), `"routed"` (edge/cloud routing; needs `router=`)

With `apyrobo[llm]` installed, `Agent()` plans with an LLM and needs an API key; when the call fails it falls back to the rule planner and logs a warning. Pass `provider="rule"` to plan without a key.

---

## Safety

### `SafetyEnforcer`

```python
from apyrobo import SafetyEnforcer
```

| Method | Signature | Description |
|--------|-----------|-------------|
| `__init__()` | `(robot, policy="default")` | Wrap robot with safety |
| `move()` | `(x, y, speed=None)` | Move with full enforcement |
| `stop()` | `()` | Always allowed |
| `rotate()` | `(angle_rad, speed=None)` | Angular speed enforcement |
| `check_watchdog()` | `() -> dict \| None` | Check odometry divergence |
| `end_watch_if_arrived()` | `() -> bool` | When the last move has returned and the robot is within 0.5 m of its target, end the move timeout, the watchdog and the drive-time zone check without stopping the robot |
| `escalate()` | `(reason, context=None) -> bool` | Stop, send the webhook, wait for a person. If the stop fails, the webhook says so and the stop error is raised at once |
| `acknowledge_escalation()` | `()` | Human ACK |
| `swap_policy()` | `(new_policy) -> SafetyPolicy` | Hot-swap policy |
| `add_collision_zone()` | `(zone: dict)` | Add zone at runtime; `ValueError` if min > max or a bound is not a number |
| `check_battery()` | `(distance_m=0) -> dict` | Battery status |

**Properties:** `violations`, `interventions`, `audit_log`, `policy`, `robot_id`

---

### `SafetyPolicy`

```python
from apyrobo import SafetyPolicy
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `name` | `str` | `"default"` | Policy name |
| `max_speed` | `float` | `1.5` | Speed cap (m/s); must be finite and above 0, else `ValueError` |
| `max_angular_speed` | `float` | `2.0` | Angular speed cap (rad/s); must be finite and above 0, else `ValueError` |
| `collision_zones` | `list[dict]` | `[]` | No-go rectangles (`x_min`, `x_max`, `y_min`, `y_max`; a bound left out is open) or simple polygons (`points`: `[[x, y], ...]`); `ValueError` if min > max, a bound is not a number, or a polygon is not simple |
| `human_proximity_limit` | `float` | `0.5` | Min human distance (m), 0 or more |
| `move_timeout` | `float \| None` | `120.0` | Auto-stop after (s); above 0, `None` for no timeout. Ignored once the move has returned and the robot has been within 0.5 m of its target |
| `watchdog_tolerance` | `float` | `2.0` | Max odometry divergence (m), 0 or more, infinity to never stop for it: how far the robot may fall back from its closest approach to the commanded position before the watchdog stops it. A robot still driving toward a distant goal is not stopped. The watchdog checks every `watchdog_interval` (2 s) after a move until `stop()`, `cancel()` or `disconnect()`, or until the enforcer is no longer referenced and its `move_timeout` has passed |
| `min_battery_pct` | `float` | `15.0` | Min battery to accept tasks, 0 to 100; 0 for no floor |
| `speed_profile` | `SpeedProfile \| None` | `None` | Ramp-up/ramp-down envelope; kept on the policy but not applied to moves |
| `escalation_timeout` | `float \| None` | `300.0` | Seconds `escalate()` waits for a person before it returns `False` with the robot still stopped; above 0, `None` to wait until someone answers |
| `watchdog_interval` | `float` | `2.0` | Seconds between two watchdog checks during a move; above 0, else `ValueError` |
| `allowed_areas` | `list[dict]` | `[]` | Areas a move target must fall in, as rectangles or simple polygons in the same two forms as `collision_zones`; a target outside every area is refused. Empty means anywhere outside the collision zones |
| `check_zones_during_move` | `bool` | `False` | When `True`, each watchdog tick during a move (every `watchdog_interval`) also checks the robot's reported position: entering a collision zone, or leaving every allowed area, stops the robot and records `zone_entered_during_move` or `left_allowed_area_during_move`. It checks the odometry the adapter reports, not sensors, and only as often as the watchdog runs; a zone or area the robot was already in when the move started counts only after it has left it once. If the adapter's `get_position_age()` says the position is older than 1 s or two watchdog intervals, whichever is longer, the robot is stopped with `position_stale_during_move`. `apyrobo mcp --check-zones-during-move` turns it on for the MCP server |

A limit that could never act, such as `min_battery_pct` of NaN or `move_timeout`
of infinity, raises `ValueError` when the policy is made.

**Built-in policies:** `"default"`, `"strict"`

---

## Swarm

### `SwarmBus`

```python
from apyrobo import SwarmBus
```

| Method | Signature | Description |
|--------|-----------|-------------|
| `register()` | `(robot: Robot)` | Add robot to swarm |
| `unregister()` | `(robot_id: str)` | Remove robot |
| `send()` | `(sender, target, message, msg_type)` | Send targeted message |
| `broadcast()` | `(sender, message, msg_type)` | Broadcast to all |
| `on_message()` | `(robot_id, handler)` | Per-robot handler |
| `on_any()` | `(handler)` | Global handler |

**Properties:** `robot_ids`, `robot_count`, `message_log`

### `SwarmCoordinator`

```python
from apyrobo import SwarmCoordinator
```

| Method | Signature | Description |
|--------|-----------|-------------|
| `split_task()` | `(task, agent) -> list[RobotAssignment]` | Split task across robots |
| `execute_task()` | `(task, agent, on_event=None) -> TaskResult` | Full swarm execution |

**Properties:** `assignments`, `events`

---

## Observability

### `MetricsCollector`

```python
from apyrobo.observability import MetricsCollector, on_event
```

| Method | Description |
|--------|-------------|
| `handle_event(event)` | Process an observability event |
| `prometheus_text()` | Prometheus text exposition format |
| `get_skill_metrics(skill_id=None)` | Per-skill or all-skill metrics |
| `summary()` | High-level metrics summary |

### `AlertManager`

```python
from apyrobo.observability import AlertManager, AlertRule
```

| Method | Description |
|--------|-------------|
| `add_rule(rule)` | Register an alert rule |
| `add_callback(fn)` | Callback when rule fires |
| `check_event(event)` | Check rules against event |

**Metrics:** `"skill_failure_rate"`, `"graph_failure_rate"`, `"avg_skill_latency_ms"`, `"event_rate"`

### `TimeSeriesStore`

```python
from apyrobo.observability import TimeSeriesStore
```

| Method | Description |
|--------|-------------|
| `handle_event(event)` | Record event as InfluxDB line protocol |
| `lines()` | Get buffered line protocol lines |
| `flush_to_file(path)` | Write to file |
| `record(measurement, tags, fields)` | Record arbitrary metric |

---

## Persistence

### `StateStore` / `SQLiteStateStore` / `RedisStateStore`

```python
from apyrobo.persistence import StateStore, SQLiteStateStore, RedisStateStore
```

| Method | Signature | Description |
|--------|-----------|-------------|
| `begin_task()` | `(task_id, metadata, robot_id, total_steps)` | Record task start |
| `update_task()` | `(task_id, step, total_steps, status)` | Update progress |
| `complete_task()` | `(task_id, result)` | Mark completed |
| `fail_task()` | `(task_id, error)` | Mark failed |
| `get_task()` | `(task_id) -> TaskJournalEntry` | Get task by ID |
| `get_interrupted_tasks()` | `() -> list` | Tasks running at crash |
| `get_recent_tasks()` | `(limit=20) -> list` | Recent tasks |
| `set()` / `get()` | Key-value store | Generic state |

---

## REST API (OperationsApiServer)

### Endpoints

| Method | Path | Description | Auth |
|--------|------|-------------|------|
| `GET` | `/health` | Health check | Optional |
| `GET` | `/robots` | List robots with capabilities | Optional |
| `POST` | `/tasks` | Submit a task (returns 202) | Optional |
| `GET` | `/tasks/{id}` | Get task status | Optional |
| `DELETE` | `/tasks/{id}` | Mark a task cancelled | Optional |

A task runs only when the server has an `agent` and the request's `robot_id`
names a robot on the `swarm_bus`. Otherwise its status becomes `failed`, with
an `error` saying why; nothing is run. `DELETE` sets the status to `cancelled`:
a task still queued never starts, and the status stays `cancelled` however a
running task ends. It does not stop a robot that is already driving; call
`stop()` on the robot for that.

With the rule planner (`Agent(provider="rule")`), a task is held to the
checks `apyrobo mcp` makes before anything moves: one that names no place
it can read, like the example below, or several places, or a step it would
drop, becomes `failed` with the reason in `error`. Give coordinates, like
`"go to (3, 3)"`, or use an Agent with an LLM provider.

### Authentication

When an `AuthManager` is provided, all endpoints require an `X-API-Key` header.
Requests without a valid key receive `401 Unauthorized`.

### Usage

```python
from apyrobo.operations import OperationsApiServer
from apyrobo.auth import AuthManager

auth = AuthManager()
auth.add_user("admin", role="admin", api_key="my-secret-key")

server = OperationsApiServer(
    port=8081,
    auth_manager=auth,
    swarm_bus=bus,       # optional: auto-discover robots
    state_store=store,   # optional: persist task state
    agent=agent,         # optional: execute tasks via Agent
)
server.start()
```

### `POST /tasks` Request/Response

```json
// Request
{"task": "deliver package to room 3", "robot_id": "tb4"}

// Response (202)
{"task_id": "a1b2c3d4e5", "status": "queued"}
```

---

## Scheduled Tasks (ScheduledTaskRunner)

### `ScheduledTaskRunner`

```python
from apyrobo.operations import ScheduledTaskRunner
```

| Method | Signature | Description |
|--------|-----------|-------------|
| `add_interval_job()` | `(name, interval_s, fn)` | Register a periodic callable |
| `add_task()` | `(name, cron_expr, task_description, robot, agent)` | Register an agent-based cron task |
| `start()` | `()` | Start the background scheduler thread |
| `stop()` | `()` | Stop the scheduler and join thread |

### Cron Expressions

| Expression | Interval |
|------------|----------|
| `*/30 * * * *` | Every 30 minutes |
| `0 2 * * *` | Daily at 2:00 AM |
| `0 */4 * * *` | Every 4 hours |
| `* * * * *` | Every minute |

### Usage

```python
runner = ScheduledTaskRunner(state_store=store)
# The rule planner runs tasks with coordinates. Free-text tasks such as
# "patrol warehouse" need Agent(provider="llm"); the rule planner refuses them.
runner.add_task("patrol", "*/30 * * * *", "go to (1, 2)", robot, agent)
runner.add_interval_job("heartbeat", 60, lambda: print("alive"))
runner.start()
```

---

## Generating Full API Docs

To generate browsable HTML docs from docstrings with
[pdoc](https://pdoc.dev):

```bash
pip install pdoc
pdoc apyrobo -o docs/api/
```

Open `docs/api/index.html`. The page covers everything `apyrobo` exports
(`Robot`, `Agent`, `SkillGraph`, `SafetyEnforcer`, ...). Name a submodule to
add its own page, for example `pdoc apyrobo apyrobo.safety -o docs/api/`.
Without `-o`, pdoc serves the docs on a local web server instead.
