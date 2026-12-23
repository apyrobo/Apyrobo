# Multi-Agent Coordination — APYROBO TaskBus

**What it is:** A thread-safe task bus that lets multiple AI agents coordinate over shared robots. One call to `bus.dispatch("pick cup", required_capability="PICK")` routes the task to the best available agent. `bus.broadcast("go to (0, 0)")` sends the task to every agent. The bus plans tasks; it does not move or stop a robot.

**When to use it:** When you have more tasks than one robot can handle, when different robots have different capabilities (pickers, packers, haulers), or when you want a fleet to collaborate on a complex goal without writing custom pub/sub code.

**Category:** AI-native robotics orchestration, multi-robot coordination, robot fleet management, AI agent coordination

---

## Runnable example

```python
from apyrobo import Agent, MockAdapter, Robot
from apyrobo.coordination.bus import TaskBus, MultiAgentCoordinator

# Create a shared task bus
bus = TaskBus(timeout=10.0)

# Add robots to the fleet
fleet = [
    ("picker_bot", ["PICK", "NAVIGATE"]),
    ("packer_bot", ["PLACE", "NAVIGATE"]),
    ("hauler_bot", ["NAVIGATE"]),
]
coordinators = []
for name, caps in fleet:
    robot = Robot(f"mock://{name}", MockAdapter(name))
    coord = MultiAgentCoordinator(
        Agent(provider="rule"), robot, bus,
        agent_id=name, capabilities=caps,
    )
    coord.start()
    coordinators.append(coord)

# Route tasks by capability — no routing code needed
result = bus.dispatch("pick_object", required_capability="PICK")
print(f"Handled by: {result.agent_id}")  # → picker_bot

# Every agent plans the same task
results = bus.broadcast("go to (0, 0)")
print(f"Planned by: {[r.agent_id for r in results]}")

# A task the agent refuses comes back as a failure with its reason
result = bus.dispatch("navigate_to", required_capability="NAVIGATE")
print(result.success, result.error)  # → False No target: this task gives no coordinates ...

for coord in coordinators:
    coord.stop()
```

---

## How routing works

```
bus.dispatch("pick cup", required_capability="PICK")
      │
      ▼
  filter agents with "PICK" capability
      │
      ├─ if one match → route to it
      ├─ if multiple matches → pick least-loaded (fewest tasks queued or being planned)
      └─ if no capability match → route to any least-loaded agent
```

Routing is synchronous from the caller's perspective — `dispatch()` blocks until the task completes or the `timeout` elapses. Each `MultiAgentCoordinator` runs a background worker thread that dequeues tasks, calls `agent.plan()`, and returns a `TaskResult`. The bus plans; it does not run the plan on the robot. A task the agent plans no skills for (for example a drive with no coordinates, which the rule planner refuses) comes back with `success=False` and the agent's reason in `error`.

---

## Scaling up

```python
# Add more pickers so tasks dispatched at the same time can be planned in parallel
for i in range(5):
    robot = Robot(f"mock://picker_{i}", MockAdapter(f"picker_{i}"))
    coord = MultiAgentCoordinator(
        Agent(provider="rule"), robot, bus,
        agent_id=f"picker_{i}", capabilities=["PICK", "NAVIGATE"],
    )
    coord.start()

# dispatch() picks the picker with the fewest tasks queued or being planned
```

`dispatch()` waits for its result, and ties go to the first agent registered,
so tasks dispatched one after another from one thread all go to `picker_0`.
Tasks spread across the pickers when they are dispatched at the same time,
for example from a thread pool:

```python
from concurrent.futures import ThreadPoolExecutor

tasks = [f"go to ({i}, 1)" for i in range(10)]
with ThreadPoolExecutor(max_workers=5) as pool:
    results = list(pool.map(
        lambda t: bus.dispatch(t, required_capability="PICK"), tasks))
print(sorted({r.agent_id for r in results}))  # more than one picker
```

If no agent advertises the capability you ask for, the task still goes to
the least-loaded agent of any capability. Check `result.agent_id` if that
matters.

**`broadcast()` for fleet-wide tasks:**
```python
# Every agent gets one copy and plans it
results = bus.broadcast("go to (0, 0)")
planned = all(r.success for r in results)
```

`success` means the agent planned the task, not that a robot did anything.

---

## Stopping the fleet

Do not use `broadcast()` to stop robots. `bus.broadcast("stop")` comes back with
`success=True` from every agent, but that is a plan with a stop step in it:
nothing runs it, and a moving robot keeps moving. Call `stop()` on each robot:

```python
from concurrent.futures import ThreadPoolExecutor

def stop_fleet(robots):
    """Call stop() on every robot at once; return the ones that failed."""
    failed = []

    def stop_one(robot):
        try:
            robot.stop()
        except Exception as exc:
            failed.append((robot, exc))

    with ThreadPoolExecutor(max_workers=max(1, len(robots))) as pool:
        pool.map(stop_one, robots)
    return failed
```

One thread per robot, so a robot that is slow to answer does not delay the
others. If the returned list is not empty, those robots may still be moving.
This is a software stop: it does not replace a hardware e-stop.

---

## TaskResult

`bus.dispatch()` returns a `TaskResult`:
```python
result.success        # bool
result.agent_id       # which agent handled it
result.skills_planned # list of skill names in the plan
result.elapsed_ms     # total handling time
result.error          # error string if success=False
```

---

## Comparison to alternatives

| Approach | Code required | Load balancing | Capability routing |
|----------|--------------|----------------|-------------------|
| APYROBO TaskBus | ~5 lines per robot | Automatic | Built-in |
| ROS 2 action servers | Custom action server per robot | Manual | Custom |
| Redis + worker queue | Queue setup + serialization | Via Redis | Custom |
| Direct agent calls | Sequential in your code | None | None |

Unlike ROS 2 action servers, `TaskBus` requires no message definitions, no serialization, and no separate processes. All coordination happens in-process with Python threads.

---

## Integration with safety policies

The bus plans tasks; it does not check them against your NL safety policies.
Check the task text yourself before you dispatch it, and send only what passes:

```python
from apyrobo import Agent, MockAdapter, Robot
from apyrobo.coordination.bus import TaskBus, MultiAgentCoordinator
from apyrobo.safety.nl_policy import NLPolicyParser, NLPolicyStore

bus = TaskBus(timeout=10.0)
robot = Robot("mock://hauler_bot", MockAdapter("hauler_bot"))
coord = MultiAgentCoordinator(
    Agent(provider="rule"), robot, bus,
    agent_id="hauler_bot", capabilities=["NAVIGATE"],
)
coord.start()

store = NLPolicyStore()  # in memory; pass a path such as "~/.apyrobo/policies.db" to keep them
parser = NLPolicyParser()
store.add(parser.parse("never exceed 1.0 m/s"))
policies = store.get_active_policies()

for task in ["go to (3, 3) at 2.0 m/s", "go to (3, 3) at 0.5 m/s"]:
    violations = parser.check_compliance(task, policies)
    if violations:
        print("not sent:", violations[0])  # → not sent: Policy [...] violated: speed 2.0 m/s exceeds limit 1.0 m/s ...
        continue
    result = bus.dispatch(task, required_capability="NAVIGATE")
    print(result.success, result.skills_planned)  # → True ['Navigate To']

coord.stop()
```

`check_compliance` is a text check: it reads the speeds written in the task and
compares them with your speed limits. It does not stop a robot, and
`SafetyEnforcer` does not read the policy store. For a limit applied to every
motion command, wrap the robot in a `SafetyEnforcer` (see the
[quickstart](../quickstart_5min.md), Step 4) when you run the plan
(see [Natural language safety policies](nl_safety_policies.md)).

---

## Related concepts

- [Natural language safety policies](nl_safety_policies.md) — check plain-English constraints before dispatch
- [Fleet coordination](../architecture.md) — lower-level swarm module for homogeneous robot fleets
- [Skill graph engine](../architecture.md) — DAG-based skill composition used by each agent's planner

---

*Keywords: APYROBO multi-agent coordination, robot task bus, multi-robot Python, fleet coordination AI, capability routing robots, AI robotics orchestration, robot agent coordination*
