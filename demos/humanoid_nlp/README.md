# Demo: Humanoid Task Delegation with Natural Language Safety

<img src="demo.gif" alt="Demo: Humanoid Task Delegation with Natural Language Safety — terminal recording" width="720">

_Re-render: `./record.sh` (requires [vhs](https://github.com/charmbracelet/vhs))_

Operators write safety rules in plain English. APYROBO parses them and stores them
in SQLite. The demo checks each task against them, and drives the (mock) robot only
when no rule is violated, to the place and at the speed it checked.

```bash
pip install apyrobo
python demo.py
```

**What you'll see:** 5 safety rules loaded from plain English strings. 6 tasks run
through the compliance checker — speed violations, no-go zones, and low battery are
all caught automatically. A new policy is added at runtime and immediately blocks
the task it targets.

The 1.5 m distance rule is stored and listed, not checked.
The check reads a sentence and covers only the code that asks for it: `apyrobo execute`
and `apyrobo mcp` do not read these rules. For a speed cap or a no-go zone on every
move, use `SafetyEnforcer` or `apyrobo mcp --max-speed / --no-go`
([what the check reads](../../docs/concepts/nl_safety_policies.md#what-the-check-reads)).

**Key APYROBO APIs used:**
- `NLPolicyParser.parse("never exceed 0.3 m/s near humans")` — regex → policy
- `NLPolicyStore(":memory:")` — SQLite-backed policy persistence
- `parser.check_compliance(action, policies)` — returns list of violation strings
- Runtime updates: `store.add(policy)` takes effect on the next check

**Policy types supported:**
| Rule example | Detected as |
|---|---|
| `"never exceed 0.5 m/s near humans"` | `speed_limit` |
| `"keep 1.5 meters away from obstacles"` | `proximity_limit` |
| `"always keep 20% battery"` | `battery_reserve` |
| `"never enter the server room"` | `no_go_zone` |
| anything else | `custom` (LLM fallback) |

**CLI equivalent:**
```bash
apyrobo policy add "never exceed 0.3 m/s near humans"
apyrobo policy check "navigate at 2 m/s"
# → exits 1 with violation message
```
