"""An LLM-parsed rule of a checked type must carry the key the check reads.

check_compliance reads max_speed_ms, min_battery_pct and zone_name(s) as
they are stored. Before this check, an LLM reply such as
{"constraint_type": "speed_limit", "parameters": {"max_speed": 0.5}} was
stored as a speed_limit that every action passed, a "0.5" string made the
check raise TypeError, and NaN passed everything. Such replies are now
stored as custom rules (which are listed as not checked) with a warning.
"""

from __future__ import annotations

import json
import logging

import pytest

from apyrobo.safety.nl_policy import NLPolicyParser

RULE = "keep it slow around the loading dock"
ACTION = "navigate at 3.0 m/s"
LOGGER = "apyrobo.safety.nl_policy"


class Replies:
    def __init__(self, text: str) -> None:
        self.text = text
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.text


def _parse(reply: str):
    return NLPolicyParser(agent=Replies(reply)).parse(RULE)


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == LOGGER and r.levelno == logging.WARNING
    ]


BAD_REPLIES = [
    # the three replies reproduced on main
    '{"constraint_type": "speed_limit", "parameters": {"max_speed": 0.5}}',
    '{"constraint_type": "speed_limit", "parameters": {"max_speed_ms": "0.5"}}',
    '{"constraint_type": "speed_limit", "parameters": {"max_speed_ms": NaN}}',
    '{"constraint_type": "speed_limit", "parameters": {"max_speed_ms": Infinity}}',
    '{"constraint_type": "speed_limit", "parameters": {"max_speed_ms": true}}',
    '{"constraint_type": "speed_limit", "parameters": [0.5]}',
    '{"constraint_type": "speed_limit"}',
    '{"constraint_type": "battery_reserve", "parameters": {"min_battery_pct": "20"}}',
    '{"constraint_type": "battery_reserve", "parameters": {"battery": 20}}',
    '{"constraint_type": "no_go_zone", "parameters": {"zone_name": ""}}',
    '{"constraint_type": "no_go_zone", "parameters": {"zone": "dock"}}',
    '{"constraint_type": "no_go_zone", "parameters": {"zone_names": "dock"}}',
    '{"constraint_type": "no_go_zone", "parameters": {"zone_names": ["dock", 3]}}',
    '{"constraint_type": "speedlimit", "parameters": {"max_speed_ms": 0.5}}',
    '{"constraint_type": ["speed_limit"], "parameters": {"max_speed_ms": 0.5}}',
]


@pytest.mark.parametrize("reply", BAD_REPLIES)
def test_unusable_checked_reply_becomes_custom_with_a_warning(
    reply: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        policy = _parse(reply)
    assert policy.constraint_type == "custom"
    assert policy.parameters == {"raw": RULE}
    msgs = _warnings(caplog)
    assert len(msgs) == 1
    assert RULE in msgs[0]
    assert "not checked" in msgs[0]


@pytest.mark.parametrize("reply", BAD_REPLIES[:3])
def test_reproduced_replies_never_pass_silently_or_crash(reply: str) -> None:
    policy = _parse(reply)
    # custom rules are not checked, and the check itself must not raise
    assert NLPolicyParser().check_compliance(ACTION, [policy]) == []
    assert policy.constraint_type != "speed_limit"


def test_usable_speed_limit_reply_is_kept_and_checked() -> None:
    policy = _parse('{"constraint_type": "speed_limit", "parameters": {"max_speed_ms": 0.5}}')
    assert policy.constraint_type == "speed_limit"
    assert policy.source == "llm"
    violations = NLPolicyParser().check_compliance(ACTION, [policy])
    assert len(violations) == 1
    assert "exceeds limit 0.5 m/s" in violations[0]


def test_integer_limits_and_zone_lists_are_kept() -> None:
    speed = _parse('{"constraint_type": "speed_limit", "parameters": {"max_speed_ms": 1}}')
    assert speed.constraint_type == "speed_limit"
    battery = _parse(
        '{"constraint_type": "battery_reserve", "parameters": {"min_battery_pct": 20}}'
    )
    assert battery.constraint_type == "battery_reserve"
    zones = _parse(
        '{"constraint_type": "no_go_zone", "parameters": {"zone_names": ["dock", "lab"]}}'
    )
    assert zones.constraint_type == "no_go_zone"
    assert NLPolicyParser().check_compliance("go to the lab", [zones])


def test_unchecked_types_keep_their_parameters() -> None:
    reply = {"constraint_type": "time_window", "parameters": {"start": "09:00"}}
    policy = _parse(json.dumps(reply))
    assert policy.constraint_type == "time_window"
    assert policy.parameters == {"start": "09:00"}


def test_prompt_names_the_keys_the_check_reads() -> None:
    fake = Replies('{"constraint_type": "custom", "parameters": {}}')
    NLPolicyParser(agent=fake).parse(RULE)
    (prompt,) = fake.prompts
    for key in ("max_speed_ms", "min_battery_pct", "zone_name"):
        assert key in prompt
