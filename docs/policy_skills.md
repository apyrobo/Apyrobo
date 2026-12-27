# Policy-backed skills — run a VLA / LeRobot policy safely

Neural policies (π0, OpenVLA, anything LeRobot-shaped) can't be formally
certified, so the VLA deployment literature treats **runtime safety
monitors as mandatory**. APYROBO already is one: `apyrobo.skills.policy`
makes a learned policy just another skill-graph node, wrapped in the same
safety envelope, timeout, and recovery semantics as every other skill.

## The 60-second version

```python
from apyrobo import Robot, SafetyEnforcer
from apyrobo.skills.policy import PolicyRunner

robot = Robot.discover("ros2://base1")
enforcer = SafetyEnforcer(robot)              # clamps + audit trail

result = PolicyRunner(
    policy=my_policy,                         # anything with select_action(obs)
    robot=enforcer,                           # the enforcer is robot-shaped
    hz=5.0,
    max_duration_sec=60.0,
    success=lambda obs: obs["x"] > 2.0,
).run()

print(result.success, result.stop_reason, result.clamped_steps)
```

Or inside a plan:

```python
graph.add_skill(BUILTIN_SKILLS["run_policy"],
                parameters={"policy": my_policy, "max_duration_sec": 60.0})
```

## What the runner guarantees

| Guarantee | Mechanism |
|-----------|-----------|
| A runaway policy cannot ask for more than one bounded step | `max_step_m` per tick, enforced by the runner itself |
| Speed limits, collision zones, audit trail | pass a `SafetyEnforcer` as `robot` — its clamps apply to every action |
| Episodes always end | `max_duration_sec`, optional `max_steps` |
| Failures fail closed | any policy/robot exception, or a NaN/inf action or position, aborts the episode before a move is sent; `robot.stop()` runs in a `finally` |
| Observable outcome | `PolicyResult`: success, stop reason, steps, clamped-step count, trajectory |

## The Policy contract

Anything with `select_action(observation: dict) -> dict | None`
(optionally `reset()`). Observations carry `x`, `y`, `position`, `theta`
by default (override with `observe=`). Actions are position deltas
`{"dx", "dy"}` (the common VLA base-action shape) or absolute targets
`{"x", "y"}`. Returning `None` ends the episode.

## Wrapping a LeRobot policy

Torch stays **your** dependency — APYROBO core never imports it:

```python
from collections.abc import Mapping

class LeRobotBasePolicy:
    def __init__(self, lerobot_policy, to_tensor, from_tensor):
        self._p = lerobot_policy
        self._to, self._from = to_tensor, from_tensor
    def reset(self):
        self._p.reset()
    def select_action(self, obs):
        out = self._p.select_action(self._to(obs))
        if isinstance(out, Mapping):   # LeRobot >= 0.7 PolicyOutput
            out = out["action"]
        return self._from(out)
```

`to_tensor`/`from_tensor` are your observation/action mappings (camera
tensors in, base deltas out). Since LeRobot 0.7.0, `select_action` returns
either a bare action tensor or, for a policy that predicts more than actions
(a subtask, boxes, a future frame), a `PolicyOutput` dict with the action
under `"action"` and the rest under `"prediction"`. The wrapper takes the
action out either way (`from collections.abc import Mapping`); LeRobot's own
`lerobot.processor.policy_output_to_transition` does the same if you use its
processor pipeline. The wrapper and example are written against
`lerobot>=0.7,<0.8`; the stand-in policy in the example returns the
`PolicyOutput` shape on its first tick so the test covers it, but no real
LeRobot install runs in CI. Run it in sim first: the same `PolicyRunner`
drives `mock://` and the Gazebo stack unchanged.

Runnable version: [`examples/04_learned_policy_safety.py`](../examples/04_learned_policy_safety.py)
wraps a LeRobot-shaped stand-in policy (plain lists instead of tensors, no
torch needed) and runs three episodes on `mock://`: a nominal run, a
one-off 25 m runaway action clamped to a single 0.5 m step, and a drift
into a keep-out zone that the `SafetyEnforcer` rejects, ending the episode
with the robot stopped. `tests/test_example_learned_policy.py` checks all three.

## A real checkpoint: `lerobot/vqbet_pusht`

[`examples/08_lerobot_checkpoint.py`](../examples/08_lerobot_checkpoint.py)
loads a trained LeRobot checkpoint,
[`lerobot/vqbet_pusht`](https://huggingface.co/lerobot/vqbet_pusht) (VQ-BeT
trained on PushT, Apache-2.0, ~158 MB downloaded on first run), and drives
`mock://` with it through the same wrapper, `PolicyRunner` and
`SafetyEnforcer`. PushT's action is the agent's absolute target in pixels
(0 to 512); the example maps one pixel to 0.01 m, so each action becomes an
absolute `{"x", "y"}` target on a 5.12 m square. `observation.state` is the
mock robot's pose in the same pixels and `observation.image` is a blank
96x96 frame. The targets are the checkpoint's real outputs for those
inputs, not a solved task: nothing is being pushed. One episode drives 15
ticks on an open floor; the other puts a no-go rectangle across that path,
and the enforcer refuses the move into it and the robot is stopped outside.

It needs Python 3.12 or newer (lerobot 0.7.0 requires it). On a CPU-only
machine, keep the version caps on the first line: lerobot 0.7 needs torch
below 2.16, and if the CPU index's newest torch is installed first, pip
swaps it for the CUDA build from PyPI, about 3 GB more.

```bash
pip install "torch<2.16" "torchvision<0.30" --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[lerobot]"
python examples/08_lerobot_checkpoint.py
```

Its tests in `tests/test_example_learned_policy.py` replace the loader with a
stub of the same `select_action` shape and skip where lerobot is not
installed, which includes CI; the real checkpoint has only been run by hand.

## Honesty line

Verified with deterministic mock policies, including an adversarial
runaway policy that the bounds must contain (`tests/test_policy_skills.py`).
Run by hand against one real LeRobot checkpoint (VQ-BeT on PushT, above),
on `mock://` with a blank camera frame; not in CI, and not yet against a VLA
checkpoint.
