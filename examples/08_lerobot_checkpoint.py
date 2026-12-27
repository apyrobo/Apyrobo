#!/usr/bin/env python3
"""
A real LeRobot checkpoint driving mock:// through the safety envelope.

``examples/04_learned_policy_safety.py`` uses a stand-in policy. This one
loads a trained checkpoint, ``lerobot/vqbet_pusht`` (VQ-BeT trained on
PushT, Apache-2.0, ~158 MB from the Hugging Face Hub on first run), and puts
every action it returns through ``PolicyRunner`` + ``SafetyEnforcer`` on
``mock://`` in two episodes:

  1. open floor  — no zone; the checkpoint's targets are driven for
                   15 ticks, each tick bounded to 0.5 m by the runner
  2. no-go zone  — the same checkpoint with a keep-out rectangle across
                   the path it took in episode 1; the enforcer refuses
                   the move into it, the episode fails closed, the robot
                   is stopped outside the zone and the refusal is audited

How the checkpoint is wired to a mobile base. PushT's action is the
agent's absolute target position, [x, y] in pixels in [0, 512]. Here one
pixel is 0.01 m, so the action becomes an absolute ``{"x", "y"}`` target
on a 5.12 m square, and ``observation.state`` is the mock robot's pose in
the same pixels. ``observation.image`` is a blank 96x96 frame: there is no
camera and no T block on ``mock://``.

So the targets printed below are this checkpoint's real outputs for those
inputs, but they do not solve any task: the policy is not pushing anything.
What the example shows is the part that does not depend on the task: a
real learned policy's actions, whatever they are, pass through the same
runner bound and enforcer as any other command, and a move into a no-go
zone is refused before it reaches the robot.

Needs Python 3.12+ (lerobot 0.7.0 requires it). On a CPU-only machine,
install torch from the CPU index first, then the extra. Keep the caps:
lerobot 0.7 needs torch below 2.16, so with the newest CPU torch pip
replaces it with the CUDA build from PyPI (about 3 GB more):

    pip install "torch<2.16" "torchvision<0.30" --index-url https://download.pytorch.org/whl/cpu
    pip install -e ".[lerobot]"
    python examples/08_lerobot_checkpoint.py
"""
from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from typing import Any

from apyrobo import Robot
from apyrobo.safety.enforcer import SafetyEnforcer, SafetyPolicy
from apyrobo.skills.policy import PolicyResult, PolicyRunner

REPO = "lerobot/vqbet_pusht"
M_PER_PX = 0.01                 # one PushT pixel = 1 cm: 512 px = 5.12 m
START = (2.56, 2.56)            # the middle of the 5.12 m square
STEPS = 15
# Keep-out rectangle across the path the checkpoint takes from START: in our
# runs it heads up and to the right and crosses x 3.2 to 3.8 near y 1.5.
NO_GO_ZONE = {"name": "workcell", "x_min": 3.2, "x_max": 3.8, "y_min": 0.8, "y_max": 2.2}

INSTALL_HINT = """\
This example needs LeRobot, which a plain 'pip install apyrobo' does not
include. It needs Python 3.12 or newer (this is Python {}.{}); on an older
Python the [lerobot] extra installs nothing. On a CPU-only machine, from a
clone of the repo:

    pip install "torch<2.16" "torchvision<0.30" --index-url https://download.pytorch.org/whl/cpu
    pip install -e ".[lerobot]"

To see a policy go through the same checks without it, run
examples/04_learned_policy_safety.py.""".format(*sys.version_info[:2])


# ── Loading the checkpoint ─────────────────────────────────────────────
class CheckpointPolicy:
    """A LeRobot policy with its pre/post processors, behind LeRobot's calls.

    ``select_action(batch)`` takes the raw batch (pixels, unnormalised) and
    returns the action tensor in PushT pixels, shape (1, 2).
    """

    def __init__(self, policy: Any, preprocess: Any, postprocess: Any) -> None:
        self._policy, self._pre, self._post = policy, preprocess, postprocess

    def reset(self) -> None:
        self._policy.reset()

    def select_action(self, batch: dict[str, Any]) -> Any:
        import torch

        with torch.no_grad():
            return self._post(self._policy.select_action(self._pre(batch)))


def load_checkpoint(repo: str = REPO) -> CheckpointPolicy:
    """Download (first run only) and load the checkpoint on CPU."""
    try:
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.vqbet.modeling_vqbet import VQBeTPolicy
    except ModuleNotFoundError as exc:
        if exc.name != "lerobot":       # installed but broken: show the real error
            raise
        sys.exit(INSTALL_HINT)

    policy = VQBeTPolicy.from_pretrained(repo)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=repo,
        preprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    return CheckpointPolicy(policy, pre, post)


# ── Mapping between the checkpoint and the robot ───────────────────────
def to_batch(obs: dict[str, Any]) -> dict[str, Any]:
    """The robot's pose in PushT pixels, plus a blank camera frame."""
    import torch

    return {
        "observation.image": torch.zeros(1, 3, 96, 96),
        "observation.state": torch.tensor([[obs["x"] / M_PER_PX, obs["y"] / M_PER_PX]]),
    }


def from_action(action: Any) -> dict[str, float]:
    """PushT's absolute target in pixels → an absolute target in metres."""
    values = action.reshape(-1).tolist() if hasattr(action, "reshape") else list(action)
    px, py = (float(v) for v in values[:2])
    return {"x": px * M_PER_PX, "y": py * M_PER_PX}


class LeRobotBasePolicy:
    """Wrap LeRobot's ``reset``/``select_action`` as an APYROBO policy.

    The same wrapper as in example 04: LeRobot >= 0.7 may return a
    ``PolicyOutput`` dict with the action under ``"action"``.
    """

    def __init__(
        self,
        lerobot_policy: Any,
        to_batch: Callable[[dict[str, Any]], Any],
        from_action: Callable[[Any], dict[str, float]],
    ) -> None:
        self._p = lerobot_policy
        self._to, self._from = to_batch, from_action
        self.targets: list[tuple[float, float]] = []

    def reset(self) -> None:
        self._p.reset()
        self.targets = []

    def select_action(self, obs: dict[str, Any]) -> dict[str, float]:
        out = self._p.select_action(self._to(obs))
        if isinstance(out, Mapping):    # LeRobot >= 0.7 PolicyOutput
            out = out["action"]
        target = self._from(out)
        self.targets.append((target["x"], target["y"]))
        return target


# ── Episodes ───────────────────────────────────────────────────────────
def run_episode(
    checkpoint: Any, zones: list[dict[str, Any]], name: str,
) -> tuple[PolicyResult, SafetyEnforcer, list[tuple[float, float]]]:
    robot = Robot.discover(f"mock://lerobot-{name}")
    robot.move(x=START[0], y=START[1])          # start in the middle of the square
    enforcer = SafetyEnforcer(
        robot, policy=SafetyPolicy(name=name, collision_zones=zones),
    )
    policy = LeRobotBasePolicy(checkpoint, to_batch, from_action)
    runner = PolicyRunner(
        policy=policy,
        robot=enforcer,          # every action goes through the enforcer
        hz=10.0,
        max_steps=STEPS,
        max_step_m=0.5,          # the runner's own per-tick bound
        real_time=False,
    )
    return runner.run(), enforcer, policy.targets


def main(verbose: bool = True) -> dict[str, tuple[PolicyResult, SafetyEnforcer, list]]:
    checkpoint = load_checkpoint()
    results = {
        "open_floor": run_episode(checkpoint, [], "open-floor"),
        "no_go": run_episode(checkpoint, [NO_GO_ZONE], "workcell"),
    }
    if verbose:
        for name, (r, enf, targets) in results.items():
            x, y = r.final_position
            print(f"{name:>10}: stop={r.stop_reason} steps={r.steps} "
                  f"clamped={r.clamped_steps} final=({x:.2f}, {y:.2f})")
            shown = ", ".join(f"({tx:.2f}, {ty:.2f})" for tx, ty in targets[:5])
            print(f"            first targets from the checkpoint (m): {shown}, ...")
            for v in enf.violations:
                vx, vy = v["requested_position"]
                print(f"            refused: {v['type']} at ({vx:.2f}, {vy:.2f})")
            if r.error:
                print(f"            error: {r.error}")
    return results


if __name__ == "__main__":
    main()
