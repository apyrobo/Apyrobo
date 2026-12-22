"""The usage example in apyrobo.skills.policy's docstring runs as written.

It is what ``help(apyrobo.skills.policy)`` shows. It used to read
``obs["distance_to_goal"]``, a key the default observation does not have,
so a copied example ended every episode at once with ``KeyError`` and
``stop_reason="error"``. It also named ``ros2://arm1`` for a runner that
drives a base in x/y.
"""
from __future__ import annotations

import re
import textwrap

import apyrobo.skills.policy as policy_mod


def _example_source() -> str:
    doc = policy_mod.__doc__ or ""
    start = doc.index("    from apyrobo import Robot, SafetyEnforcer")
    end = doc.index("    result = runner.run()") + len("    result = runner.run()")
    return textwrap.dedent(doc[start:end])


class _Forward:
    """Drives +x in 0.3 m steps; the example's success test ends it."""

    def select_action(self, obs):
        return {"dx": 0.3, "dy": 0.0}


def test_docstring_example_reaches_success_on_mock():
    ns: dict = {"my_policy": _Forward()}
    src = _example_source().replace("hz=5.0", "hz=5.0, real_time=False")
    exec(compile(src, "policy-docstring", "exec"), ns)
    result = ns["result"]
    assert result.error is None, result.error
    assert result.stop_reason == "success"
    assert result.success is True


def test_docstring_reads_only_default_observation_keys():
    from apyrobo import Robot

    keys = set(policy_mod.PolicyRunner._default_observe(Robot.discover("mock://doc")))
    read = set(re.findall(r'obs\["(\w+)"\]', policy_mod.__doc__ or ""))
    assert read, "the example should show a success test"
    assert read <= keys, f"docstring reads {sorted(read - keys)} not in {sorted(keys)}"


def test_docstring_example_uses_a_base_uri():
    assert "arm1" not in _example_source()
