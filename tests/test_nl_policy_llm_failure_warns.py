"""NLPolicyParser must say so when its LLM fallback fails.

With a wrong API key the fallback raised, the error was logged at DEBUG,
and the rule came back as an unchecked "custom" policy with no line from
APYROBO saying why. A user who wrote the rule expecting it to be enforced
had no sign that the model was never asked.
"""

from __future__ import annotations

import logging

import pytest

from apyrobo.safety.nl_policy import NLPolicyParser

RULE = "only operate between 9am and 6pm on weekdays"
LOGGER = "apyrobo.safety.nl_policy"


class Raises:
    def complete(self, prompt: str) -> str:
        raise RuntimeError("AuthenticationError: Incorrect API key provided\nmore detail")


class Replies:
    def __init__(self, text: str | None) -> None:
        self.text = text

    def complete(self, prompt: str) -> str:
        return self.text  # type: ignore[return-value]


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == LOGGER and r.levelno == logging.WARNING
    ]


def test_failed_llm_call_warns_with_its_error(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        p = NLPolicyParser(agent=Raises()).parse(RULE)
    assert p.constraint_type == "custom"
    msgs = _warnings(caplog)
    assert len(msgs) == 1
    assert "LLM fallback failed" in msgs[0]
    assert "Incorrect API key provided" in msgs[0]
    assert "more detail" not in msgs[0]  # first line of the error only
    assert RULE in msgs[0]
    assert "not checked" in msgs[0]


@pytest.mark.parametrize("reply", ["I cannot help with that.", "", None])
def test_reply_without_json_warns(caplog: pytest.LogCaptureFixture, reply: str | None) -> None:
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        p = NLPolicyParser(agent=Replies(reply)).parse(RULE)
    assert p.constraint_type == "custom"
    msgs = _warnings(caplog)
    assert len(msgs) == 1
    assert RULE in msgs[0]
    assert "not checked" in msgs[0]


def test_bad_json_warns(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        p = NLPolicyParser(agent=Replies("{not json}")).parse(RULE)
    assert p.constraint_type == "custom"
    assert len(_warnings(caplog)) == 1


def test_good_reply_and_regex_rules_do_not_warn(caplog: pytest.LogCaptureFixture) -> None:
    ok = Replies('{"constraint_type": "time_window", "parameters": {"start": "09:00"}}')
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert NLPolicyParser(agent=ok).parse(RULE).source == "llm"
        assert NLPolicyParser(agent=Raises()).parse("never exceed 0.5 m/s").source == "regex"
        assert NLPolicyParser().parse(RULE).constraint_type == "custom"
    assert _warnings(caplog) == []
