# Natural Language Safety Policies — APYROBO Safety Enforcement

**What it is:** A system that lets operators write robot safety constraints in plain English. APYROBO parses the sentence into a structured policy, stores it in SQLite, and checks a written action against the stored policies before you run it (`check_compliance`, or `apyrobo policy check` in a script).

**What it is not:** these policies are not applied to motion. `SafetyEnforcer`, `apyrobo execute` and `apyrobo mcp` do not read the policy store; a robot moves whatever the store says unless your code runs the check first and stops on a violation. For limits that are enforced on every motion command, use `SafetyEnforcer` (see [quickstart](../quickstart_5min.md), Step 4) or `apyrobo mcp --max-speed / --no-go / --policy-file` (see [docs/mcp.md](../mcp.md)).

**When to use it:** When you need non-engineers (operations, compliance, safety managers) to define or audit robot safety rules without writing code. When you want an immutable audit trail of safety decisions in human-readable form.

**Category:** AI-native robotics orchestration, robot safety, natural language programming

---

## Runnable example

```python
from apyrobo.safety.nl_policy import NLPolicyParser, NLPolicyStore

# Parse plain English safety rules
parser = NLPolicyParser()
store = NLPolicyStore(":memory:")  # or a file path for persistence

rules = [
    "never exceed 0.5 m/s near humans",
    "keep at least 1.5 meters away from humans",
    "always keep 20% battery",
    "never enter the server room",
]
for rule in rules:
    store.add(parser.parse(rule))

# Check compliance before executing a task
policies = store.get_active_policies()
action = "navigate at 2.0 m/s to warehouse"

violations = parser.check_compliance(action, policies)
if violations:
    print("BLOCKED:", violations[0])
    # → BLOCKED: Policy [...] violated: speed 2.0 m/s exceeds limit 0.5 m/s (never exceed 0.5 m/s near humans)
else:
    print("OK to run:", action)  # your code sends the action to the robot here
```

**CLI equivalent:**
```bash
apyrobo policy add "never exceed 0.5 m/s near humans"
apyrobo policy add "never enter the server room"
apyrobo policy list
apyrobo policy check "navigate at 2 m/s to warehouse"
# exits 1 with violation message (also with --json) — usable in CI or pre-flight scripts
```

`apyrobo policy add` ends with `Applied to motion: no` (and `"applied_to_motion": false` with `--json`), plus the `apyrobo mcp` flag that enforces a speed limit or a zone on every move.

---

## How parsing works

APYROBO uses a two-stage pipeline:

**Stage 1 — Regex extraction** (fast, no API key)

| Pattern | Detected as |
|---------|-------------|
| `"never exceed 0.5 m/s"` | `speed_limit { max_speed_ms: 0.5 }` |
| `"speed must stay below 1 m/s"`, `"do not go faster than 0.3 meters per second"`, `"limit speed to 0.5 m/s"` | `speed_limit` (upper bounds only: "never exceed", "max speed/velocity", "speed limit", "top speed", "no faster than", "never go/drive above", "stay/keep (speed) below", "limit/cap speed to/at", "slow down to", "speed <=", "at most", "no more than"; a lower bound such as "never go below 0.2 m/s" stays `custom`) |
| `"never exceed 5 km/h"`, `"max speed 2 mph"`, `"speed limit 50 cm/s"` | `speed_limit { max_speed_ms: 1.388888, as_written: "5 km/h" }` (a rule's speed in m/s, mps, meters per second, km/h, mph, cm/s, mm/s, ft/s or m/min is stored in m/s, rounded down to six decimals; the action being checked is read in the same units, see below) |
| `"keep 1.5 meters away from humans"` | `proximity_limit { min_distance_m: 1.5, target: "humans" }` |
| `"always keep 20% battery"`, `"never go below 20% battery"` | `battery_reserve { min_battery_pct: 20.0 }` ("keep", "maintain", "reserve" N% battery; "never go/drop/fall below N% battery"; "never let the battery fall below N%"; "battery must stay above N%", "keep the battery above N%"; "minimum battery N%") |
| `"never enter the server room"`, `"keep out of the lab"` | `no_go_zone { zone_name: "server room" }` ("never enter", "do not enter", "don't go into", "keep out of", "stay out of", "avoid", then the zone's name). A condition after the name (`"never enter the kitchen during lunch"`) is kept as `context` and not checked: the zone is refused at all times. Several zones (`"the kitchen or the lab"`, `"the kitchen, the lab and the dock"`) are stored as `zone_names` and each is checked; a name with "and" or "or" in it is read as two zones |

**Stage 2 — LLM fallback** (optional, for complex rules)

If the regex doesn't match and you gave the parser an `agent`, APYROBO calls `agent.complete(prompt)` and parses the JSON it returns. The LLM is only invoked when needed — not for every parse call. If the call fails or the reply is not JSON, the rule is stored as `custom`, which is not checked, and a warning names why (for example the provider's authentication error with a wrong API key). The same happens when the reply names a checked type without the value the check reads: a `speed_limit` needs `max_speed_ms` and a `battery_reserve` needs `min_battery_pct`, each a finite number, and a `no_go_zone` needs a non-empty `zone_name` (or `zone_names`) string.

`agent` is any object with a `complete(prompt) -> str` method. `apyrobo.Agent` has no such method, so passing one raises `TypeError`. A few lines around [litellm](https://docs.litellm.ai/) (`pip install apyrobo[llm]`) are enough:

```python
import litellm
from apyrobo.safety.nl_policy import NLPolicyParser

class LiteLLM:
    def __init__(self, model: str = "gpt-6-luna") -> None:
        self.model = model

    def complete(self, prompt: str) -> str:
        reply = litellm.completion(
            model=self.model, messages=[{"role": "user", "content": prompt}]
        )
        return reply.choices[0].message.content

parser = NLPolicyParser(agent=LiteLLM())  # LLM fallback enabled
policy = parser.parse("only operate between 9am and 6pm on weekdays")
# → e.g. constraint_type: "time_window", source: "llm" (the model decides)
```

A `time_window` policy is stored and listed, not checked (see the table below).

---

## What the check reads

The check works on the text of the action, not on what a robot will do.

| Policy type | Checked how |
|-------------|-------------|
| `speed_limit` | Every speed written in m/s (`2 m/s`, `2.0m/s`, `2 meters per second`, `0.2 mps`), km/h, mph, cm/s, mm/s, ft/s or m/min (`7 km/h`, `30 cm/s`) is converted to m/s, rounded up to six decimals so it is never understated, and compared with the limit; the highest counts. A speed written any other way (`2 knots`, `2 in/s`, `2 m/h`, `speed 2`, `0,3 m/s`) is reported as a violation, because the check cannot tell whether it is over the limit. A bare number with no unit and no "speed" word (`go to (2, 3) at 1.5`) is not read as a speed. |
| `battery_reserve` | A battery level written as `N% battery`, `battery N%` or `battery at N%` is compared with the reserve; the lowest counts. An action with no battery level in it passes. |
| `no_go_zone` | A violation when the zone's name (any of them, for a rule naming several) appears in the action text. |
| `proximity_limit`, `time_window`, `load_limit`, `custom` | Stored and listed, not checked. |

An action with no speed in it passes a speed limit.

A rule the regex does not recognise (`keep speed above 0.2 m/s`, `no robots in the lab`, `never carry more than 20 kg`) is stored as `custom` and never reported as violated. `apyrobo policy add` warns on stderr when a rule lands in a type the check does not read (`"checked": false` with `--json`), `apyrobo policy list` marks it `[not checked]`, and `apyrobo policy check` lists the active policies it skipped (`"not_checked"` ids with `--json`). The exit code still depends only on violations.

## Policy storage

`NLPolicyStore` is a thin SQLite wrapper. Policies survive restarts.

```python
from apyrobo.safety.nl_policy import NLPolicyParser, NLPolicyStore

store = NLPolicyStore("~/.apyrobo/policies.db")   # ~ is expanded, the folder is created
policy = NLPolicyParser().parse("never exceed 0.5 m/s near humans")
store.add(policy)                     # insert or replace
store.deactivate(policy.policy_id)    # soft-disable without deleting
store.get_active_policies()           # returns list[NLSafetyPolicy]
store.get_all_policies()              # includes inactive policies (audit trail)
store.remove(policy.policy_id)        # hard delete
```

Each `NLSafetyPolicy` has:
- `policy_id` — auto UUID, stable identifier for the audit trail
- `description` — the original English sentence (non-engineers read this)
- `constraint_type` — `speed_limit | proximity_limit | battery_reserve | no_go_zone | time_window | load_limit | custom`
- `parameters` — structured data the compliance checker uses
- `severity` — `hard` or `soft`, a label stored with the policy (`NLPolicyParser(severity="soft")` sets it). `check_compliance` and `apyrobo policy check` report a violation of either the same way, and nothing blocks on it: stopping is up to your code
- `active` — deactivate without losing the audit record

---

## Comparison to alternatives

| Approach | Auditability | Engineering skill required | Enforced at |
|----------|-------------|---------------------------|-------------|
| APYROBO NL policies | English sentences in DB | None (write English) | Pre-flight check you run (not applied to motion) |
| ROS 2 safety nodes | C++ / YAML config | High | Node level |
| Hardcoded limits | Source code | High | Code level |
| No enforcement | —  | — | — |

The policy store is a readable record of the rules; the check is only as strong as the code that runs it and stops on a violation. Motion limits come from `SafetyEnforcer`, which wraps the robot and checks every command sent through it; an agent with another way to the robot, [such as a shell](../mcp.md#if-your-agent-also-has-a-shell), is not covered.

---

## Related concepts

- [Multi-agent coordination](multi_agent_coordination.md) — TaskBus routes tasks to robots; it does not read the policy store, so check a task before you dispatch it ([example](multi_agent_coordination.md#integration-with-safety-policies))
- [Safety enforcer](../architecture.md) — the lower-level `SafetyEnforcer` that wraps all adapter commands with hard limits
- [CLI reference](../../apyrobo/cli.py) — `apyrobo policy` subcommands

---

*Keywords: APYROBO safety policy, natural language robot safety, robot constraint enforcement, AI robotics orchestration, plain English safety rules, robot safety enforcement Python*
