"""
examples/04_learned_policy_safety.py runs end to end and shows what it
claims: a nominal episode succeeds, a one-off runaway action is clamped to
one bounded step, and a policy steering into a keep-out zone is rejected by
the SafetyEnforcer with the robot stopped and the rejection audited.
"""
from __future__ import annotations

import importlib.util
import math
import sys
import types
from itertools import pairwise
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "04_learned_policy_safety.py"


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("learned_policy_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def results(example):
    return example.main(verbose=False)


def test_nominal_episode_reaches_goal_untouched(example, results):
    r, enforcer = results["nominal"]
    assert r.success and r.stop_reason == "success"
    assert r.clamped_steps == 0
    assert enforcer.violations == []
    assert math.dist(r.final_position, example.GOAL) < 0.05


def test_runaway_spike_is_one_bounded_step(example, results):
    r, enforcer = results["runaway"]
    assert r.success and r.stop_reason == "success"
    assert r.clamped_steps == 1
    # no tick moved further than the runner's 0.5 m bound
    traj = list(r.trajectory) + [r.final_position]
    assert max(math.dist(a, b) for a, b in pairwise(traj)) <= 0.5 + 1e-9
    assert enforcer.violations == []


def test_no_go_zone_fails_closed(example, results):
    r, enforcer = results["no_go"]
    assert not r.success and r.stop_reason == "error"
    assert "SafetyViolation" in (r.error or "")
    assert [v["type"] for v in enforcer.violations] == ["collision_zone"]
    assert any(e.event_type == "violation" for e in enforcer.audit_log)
    # the robot never entered the zone and was stopped on the way out
    x, y = r.final_position
    zone = example.NO_GO_ZONE
    assert not (zone["x_min"] <= x <= zone["x_max"] and zone["y_min"] <= y <= zone["y_max"])
    assert not enforcer.robot._adapter.is_moving


def test_adapter_wraps_lerobot_interface(example):
    inner = example.StandInPolicy(example.GOAL)
    policy = example.LeRobotBasePolicy(inner, example.to_batch, example.from_action)
    policy.reset()
    action = policy.select_action({"x": 0.0, "y": 0.0})
    assert set(action) == {"dx", "dy"}
    assert action["dx"] == pytest.approx(0.4)


def test_adapter_takes_action_out_of_policy_output(example):
    # LeRobot >= 0.7: select_action may return a PolicyOutput dict
    # ({"action": ..., "prediction": ...}) instead of a bare action.
    inner = example.StandInPolicy(example.GOAL)
    inner.reset()
    first = inner.select_action({"observation.state": [0.0, 0.0]})
    assert set(first) == {"action", "prediction"}
    second = inner.select_action({"observation.state": [0.4, 0.0]})
    assert isinstance(second, list)

    policy = example.LeRobotBasePolicy(inner, example.to_batch, example.from_action)
    policy.reset()
    assert policy.select_action({"x": 0.0, "y": 0.0}) == pytest.approx({"dx": 0.4, "dy": 0.0})
    assert policy.select_action({"x": 0.4, "y": 0.0}) == pytest.approx({"dx": 0.4, "dy": 0.0})


def test_episodes_ran_through_the_policy_output_tick(results):
    # every episode's first tick came back as a PolicyOutput and still moved
    for r, _ in results.values():
        assert r.steps >= 2
        assert r.trajectory[1][0] == pytest.approx(0.4)


# ── examples/08_lerobot_checkpoint.py: a real checkpoint, loader stubbed ──
# Runs only where lerobot (Python 3.12+) is installed, so not in CI. The
# loader is replaced by a stub with the checkpoint's select_action shape
# (a (1, 2) tensor of PushT pixels), so nothing is downloaded.
CHECKPOINT_EXAMPLE = EXAMPLE.parent / "08_lerobot_checkpoint.py"


class _StubCheckpoint:
    """Heads from the batch's state towards (440, 150) px, 40 px a call."""

    def __init__(self) -> None:
        self.calls = 0
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def select_action(self, batch):
        torch = pytest.importorskip("torch")
        state = batch["observation.state"]
        assert tuple(state.shape) == (1, 2)
        assert tuple(batch["observation.image"].shape) == (1, 3, 96, 96)
        x, y = state[0].tolist()
        dx, dy = 440.0 - x, 150.0 - y
        dist = math.hypot(dx, dy)
        k = min(1.0, 40.0 / dist) if dist else 0.0
        self.calls += 1
        return torch.tensor([[x + dx * k, y + dy * k]])


@pytest.fixture(scope="module")
def checkpoint_run():
    pytest.importorskip("lerobot")
    spec = importlib.util.spec_from_file_location("lerobot_checkpoint_example",
                                                  CHECKPOINT_EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    stub = _StubCheckpoint()
    mp = pytest.MonkeyPatch()
    mp.setattr(module, "load_checkpoint", lambda repo=module.REPO: stub)
    try:
        yield module, stub, module.main(verbose=False)
    finally:
        mp.undo()


def test_checkpoint_maps_pixels_to_metres(checkpoint_run):
    module, _, _ = checkpoint_run
    torch = pytest.importorskip("torch")
    assert module.from_action(torch.tensor([[512.0, 256.0]])) == pytest.approx(
        {"x": 5.12, "y": 2.56})
    batch = module.to_batch({"x": 1.0, "y": 2.5})
    assert batch["observation.state"][0].tolist() == pytest.approx([100.0, 250.0])


def test_checkpoint_open_floor_runs_every_step(checkpoint_run):
    _, stub, results = checkpoint_run
    r, enforcer, targets = results["open_floor"]
    assert r.stop_reason == "max_steps" and r.steps == 15
    assert enforcer.violations == []
    assert stub.resets == 2 and stub.calls >= 15
    # first call: 40 px from (256, 256) towards (440, 150), in metres
    dx, dy = 440.0 - 256.0, 150.0 - 256.0
    k = 40.0 / math.hypot(dx, dy)
    assert targets[0] == pytest.approx(((256 + dx * k) / 100, (256 + dy * k) / 100))


def test_checkpoint_into_zone_is_refused_and_stopped(checkpoint_run):
    module, _, results = checkpoint_run
    r, enforcer, _ = results["no_go"]
    assert not r.success and r.stop_reason == "error"
    assert "SafetyViolation" in (r.error or "")
    assert [v["type"] for v in enforcer.violations] == ["collision_zone"]
    assert any(e.event_type == "violation" for e in enforcer.audit_log)
    x, y = r.final_position
    zone = module.NO_GO_ZONE
    assert not (zone["x_min"] <= x <= zone["x_max"] and zone["y_min"] <= y <= zone["y_max"])
    assert not enforcer.robot._adapter.is_moving


def _load_checkpoint_example():
    spec = importlib.util.spec_from_file_location("lerobot_checkpoint_example_hint",
                                                  CHECKPOINT_EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _NoLeRobot:
    """Import hook: ``import lerobot`` fails as it does when not installed."""

    @staticmethod
    def find_spec(name, path=None, target=None):
        if name == "lerobot":
            raise ModuleNotFoundError("No module named 'lerobot'", name="lerobot")
        return None


def _forget_lerobot(monkeypatch):
    for name in [n for n in sys.modules if n.split(".")[0] == "lerobot"]:
        monkeypatch.delitem(sys.modules, name)


def test_checkpoint_example_without_lerobot_says_how_to_install(monkeypatch):
    module = _load_checkpoint_example()
    _forget_lerobot(monkeypatch)
    monkeypatch.setattr(sys, "meta_path", [_NoLeRobot, *sys.meta_path])
    with pytest.raises(SystemExit) as exc:
        module.main()
    message = str(exc.value.code)                       # a string code exits with 1
    assert 'pip install -e ".[lerobot]"' in message
    assert "Python 3.12 or newer" in message
    assert "examples/04_learned_policy_safety.py" in message
    # Every install line is one the docstring gives too.
    for line in message.splitlines():
        if line.strip().startswith("pip install "):
            assert line.strip() in module.__doc__


def test_checkpoint_example_shows_the_real_error_when_lerobot_is_broken(monkeypatch):
    module = _load_checkpoint_example()
    _forget_lerobot(monkeypatch)
    monkeypatch.setitem(sys.modules, "lerobot", types.ModuleType("lerobot"))
    with pytest.raises(ModuleNotFoundError):            # no lerobot.policies in it
        module.load_checkpoint()
