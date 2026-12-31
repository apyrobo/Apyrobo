"""
Agent — the AI planner that turns natural language into skill plans.

Model-agnostic: works with any LLM via a simple provider interface.
Includes a built-in rule-based provider for testing without any API keys.

Features:
    IN-01: Urgency forwarding through Agent.execute() via urgency= kwarg
    IN-05: Tool-calling LLM provider using function calling
    IN-06: Multi-turn planning — agent can ask clarifying questions
    IN-09: Skill-constrained prompting — inject handler signatures
"""

from __future__ import annotations

import abc
import inspect
import json
import logging
import math
import re
from typing import Any, Generator

from apyrobo.core.robot import Robot
from apyrobo.core.schemas import TaskResult, TaskStatus, RecoveryAction
from apyrobo.llm_models import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_OPENAI_MODEL,
    model_not_found,
    quiet_litellm,
)
from apyrobo.skills.skill import Skill, BUILTIN_SKILLS
from apyrobo.skills.executor import SkillGraph, SkillExecutor, ExecutionEvent, ExecutionState, SkillStatus
from apyrobo.skills.registry import SkillRegistry, DEFAULT_REGISTRY_DIR
from apyrobo.observability import trace_context, emit_event

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Provider interface
# ---------------------------------------------------------------------------


def _takes_keyword(func: Any, name: str) -> bool:
    """True if ``func`` can be called with the keyword argument ``name``."""
    try:
        params = inspect.signature(func).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(
        p.name == name or p.kind is inspect.Parameter.VAR_KEYWORD for p in params
    )


def fallback_hint(agent: Any) -> str | None:
    """
    The sentence to end a refusal with when an LLM was used and failed.

    When the LLM fails, :meth:`Agent.plan` falls back to the rule planner. A
    task that planner refuses used to end with "use Agent(provider='llm')"
    (or "use --provider llm" in the CLI), though the caller had done just
    that, and the LLM's error was only in a log line.
    """
    question = getattr(agent, "unanswered_question", None)
    if isinstance(question, str) and question:
        return (
            f"The planner asked a question ({question}) and nothing here can "
            "answer it, so the rule planner answered instead; put the answer "
            "in the task"
        )
    reason = getattr(agent, "fallback_reason", None)
    if not isinstance(reason, str) or not reason:
        return None
    first = reason.strip().splitlines()[0] if reason.strip() else type(reason).__name__
    if len(first) > 200:
        first = first[:197] + "..."
    return (
        f"The LLM planner failed ({first}), so the rule planner answered "
        "instead; fix that error to plan other tasks"
    )


# The end of the MCP server's "not understood" refusal, which fallback_hint()
# replaces whole.
MCP_OTHER_TASKS_HINT = (
    "For other tasks, use move_to and rotate directly, or start the server with --provider llm"
)

class AgentProvider(abc.ABC):
    """
    Abstract interface for LLM providers.

    Subclass this to add OpenAI, Anthropic, local models, etc.
    """

    @abc.abstractmethod
    def plan(self, task: str, available_skills: list[dict[str, Any]],
             capabilities: list[str]) -> list[dict[str, Any]]:
        """
        Given a natural language task, return a plan as a list of skill steps.

        Each step is: {"skill_id": str, "parameters": dict}
        """
        ...


# ---------------------------------------------------------------------------
# Built-in rule-based provider (no API key needed)
# ---------------------------------------------------------------------------

class RuleBasedProvider(AgentProvider):
    """
    Simple keyword-matching planner for demos and testing.

    No LLM required — maps common task phrases to skill sequences.
    Custom regex patterns can be injected via the ``patterns`` constructor
    argument and are evaluated before the built-in keyword table.

    Example::

        provider = RuleBasedProvider(patterns=[
            (r"inspect.*shelf", "inspect_shelf"),
            (r"charge", "go_to_dock"),
        ])
    """

    TASK_PATTERNS: list[tuple[list[str], list[dict[str, Any]]]] = [
        # Delivery tasks
        (
            ["deliver", "package", "bring", "transport", "carry"],
            [
                {"skill_id": "navigate_to", "parameters": {"x": 0.0, "y": 0.0}},
                {"skill_id": "pick_object", "parameters": {}},
                {"skill_id": "navigate_to", "parameters": {"x": 5.0, "y": 5.0}},
                {"skill_id": "place_object", "parameters": {}},
            ],
        ),
        # Navigation tasks
        (
            ["go to", "move to", "navigate", "drive to"],
            [
                {"skill_id": "navigate_to", "parameters": {"x": 0.0, "y": 0.0}},
            ],
        ),
        # Pick tasks
        (
            ["pick up", "grab", "grasp", "get the"],
            [
                {"skill_id": "navigate_to", "parameters": {"x": 0.0, "y": 0.0}},
                {"skill_id": "pick_object", "parameters": {}},
            ],
        ),
        # Status
        (
            ["status", "report", "where are you", "what"],
            [
                {"skill_id": "report_status", "parameters": {}},
            ],
        ),
        # Stop
        (
            ["stop", "halt", "freeze"],
            [
                {"skill_id": "stop", "parameters": {}},
            ],
        ),
    ]

    def __init__(
        self,
        patterns: "list[tuple[str, str]] | None" = None,
    ) -> None:
        self._extra_patterns: list[tuple[str, str]] = patterns or []

    # Courtesy before a request: "please", "hey robot,", "can you", "I want you to".
    _REQUEST_LEAD = (
        r"(?:(?:please|hey|hi|hello|ok|okay|now|just|robot|the\s+robot"
        r"|(?:can|could|would|will)\s+you"
        r"|i\s+(?:want|need)\s+(?:you|the\s+robot|it)\s+to"
        r"|i(?:['\u2019]?d|\s+would)\s+like\s+(?:you|the\s+robot|it)\s+to)\b[\s,:]*)*"
    )
    # Other ordinary ways to ask for one drive, at the start of a task: "head to
    # the kitchen", "return to (0, 0)", "take me to the dock". "come to a stop"
    # is a stop, not a drive.
    _DRIVE_REQUEST = re.compile(
        rf"^\s*{_REQUEST_LEAD}"
        r"(?:head|return|go\s+back|go\s+over|come|travel|proceed|send\s+the\s+robot"
        r"|take\s+me|go)\s+to\b"
        r"(?!\s+(?:a\s+)?(?:full\s+|complete\s+|dead\s+)?(?:stop|halt|rest|standstill)\b)",
        re.IGNORECASE,
    )

    @classmethod
    def drive_request(cls, task: str) -> str:
        """Write another ordinary request for one drive as 'go to ...'.

        The planner reads "go to"; "head to the kitchen", "return to (0, 0)",
        "travel to", "proceed to", "go back to", "go over to", "come to",
        "send the robot to" and "take me to" asked for the same drive and were
        refused as not understood. Only the start of a task is rewritten, so
        "go to (1, 1) and come back" keeps its own refusal for the way back,
        and the courtesy before it ("I want you to") is dropped. Every check a
        task with "go to" goes through still runs on the result.
        """
        return cls._DRIVE_REQUEST.sub("go to", task, count=1)

    # "don't", "do not", "never", "not": this planner has no way to honour a
    # negation, so it must not plan the motion that follows one.
    _NEGATION = re.compile(r"\b(?:do\s+not|don['\u2019]?t|dont|never|not)\b")
    # A condition ("if the door is open", "unless someone is there", "until
    # you see a wall", "wait for a person"): this planner has no way to check
    # one, so it would plan the drive and run it whether or not it holds.
    _CONDITION = re.compile(
        r"\b(?:if|unless|until|till|when|whenever|provided|providing"
        r"|as\s+long\s+as|in\s+case|every\s+time|each\s+time"
        r"|wait(?:ing)?\s+(?:for|until|till)"
        r"|(?:once|after|before)\s+(?:the|a|an|it|its|it's|you|they|we|i|he"
        r"|she|someone|somebody|anyone|anybody|nobody|no\s+one|everyone"
        r"|everybody|people|there))\b"
    )
    # A number in exponent form ("1e3"), which _extract_coordinates would read
    # only in part.
    _EXPONENT_NUMBER = re.compile(r"\d(?:\.\d*)?\s*e\s*[+-]?\d")
    # Three or more numbers in one coordinate group ("(1, 2, 3)"): only two
    # would be read and the rest dropped.
    # A number with no digit before its point (".5", "-.5"): the coordinate
    # reader drops the point, so "(.5, 1)" became (5, 1).
    _LEADING_POINT = re.compile(r"(?<![\w.])\.\d")
    # A fraction ("1/2"), read as its first number.
    _FRACTION = re.compile(r"\d\s*/\s*\d")
    # A target in a length unit other than metres ("(200, 300) cm", "2, 3 feet",
    # "in cm, go to (200, 300)"): the unit was dropped, so "(200, 300) cm" drove
    # to 200 m, 300 m. "in" for inches only counts at the end of a phrase, so
    # "(2, 3) in the kitchen" is not one.
    _LENGTH_UNIT = (
        r"(?:(?:cm|mm|km|dm|ft|feet|foot|inch(?:es)?|yards?|yds?|miles?"
        r"|(?:centi|milli|kilo|deci)met(?:er|re)s?)(?![a-z/]|\s*per\b))"
    )
    _OTHER_LENGTH_UNIT = re.compile(
        r"-?\d+\.?\d*\s*,\s*-?\d+\.?\d*\s*\)?\s*[\[(]?\s*"
        rf"(?:{_LENGTH_UNIT}|in(?=\s*(?:$|[.,;!?)\]]|at\b)))"
        rf"|\bin\s+{_LENGTH_UNIT}"
    )
    # A speed with a decimal comma ("speed 0,2", "0,2 m/s"), read as 0.
    _DECIMAL_COMMA_SPEED = re.compile(
        r"\bspeed\s*(?:of\s+|[:=]\s*)?-?\d+,\d|\d,\d+\s*m/s"
    )
    # A speed in a unit other than m/s, which would be ignored for the
    # default speed.
    _OTHER_SPEED_UNIT = re.compile(
        r"\d\s*(?:(?:met(?:er|re)s?|m)\s+(?:per|a|an)\s+sec(?:ond)?s?\b"
        r"|m\s*/\s*sec\b|km\s*/\s*h\b|kph\b|kmh\b|mph\b|cm\s*/\s*s\b"
        r"|mm\s*/\s*s\b|ft\s*/\s*s\b|(?:feet|foot)\s+per\s+second\b|knots?\b"
        # Per minute or hour, m/s squared, inches, "mps", metres spelled out
        # with a slash, and other lengths per time: "speed 0.2 m/min" ran at
        # 0.2 m/s, "at 0.2 mps" at the default speed.
        r"|m\s*/\s*(?:min(?:ute)?|h(?:ou)?r?)\b|m\s*/\s*s\s*(?:\u00b2|\^)"
        r"|in(?:ch(?:es)?)?\s*/\s*s|mps\b|met(?:er|re)s?\s*/\s*s"
        r"|(?:m|met(?:er|re)s?|cm|centimet(?:er|re)s?|mm|millimet(?:er|re)s?"
        r"|km|kilomet(?:er|re)s?|in(?:ch(?:es)?)?|ft|feet|foot|yards?)\s+"
        r"(?:per|a|an)\s+(?:sec(?:ond)?s?|min(?:ute)?s?|h(?:ou)?rs?)\b)"
    )
    # A speed in m/s the speed reader does not take in that wording ("at
    # most 0.2 m/s", "max 0.2 m/s"): the drive ran at the default speed.
    _MPS_NUMBER = re.compile(r"-?\d+(?:\.\d+)?\s*m\s*/\s*s\b")
    # "speed" followed by a word the speed reader does not take ("at a speed
    # of about 0.2", "speed limit 0.2"): the drive ran at the default speed.
    _HEDGED_SPEED = re.compile(
        r"\bspeed\s*(?:of\s+)?(?:(?:about|around|roughly|approx(?:imately)?"
        r"|up\s+to|at\s+most|max(?:imum)?|limit|below|under|no\s+more\s+than"
        r"|less\s+than)\s+)+[:=]?\s*-?\d"
        r"|\bspeed\s*(?:of\s+)?(?:<=?|\u2264|~)\s*-?\d"
    )
    # A turn speed ("at 0.5 rad/s", "30 degrees per second", "10 rpm"): the
    # rule planner sets no turn speed, so it used to turn at the default.
    _TURN_SPEED = re.compile(
        r"\d\s*(?:rad(?:ian)?s?|deg(?:ree)?s?|\u00b0)\s*"
        r"(?:/\s*s(?:ec(?:ond)?)?\b|per\s+sec(?:ond)?\b|a\s+second\b)"
        r"|\d\s*rpm\b"
    )
    # A choice or range of speeds ("speed 0.1 or 0.2", "at 0.1-0.2 m/s"):
    # only the first number used to be read.
    _SPEED_CHOICE = re.compile(
        r"\bspeed\s*(?:of\s+|[:=]\s*)?-?\d+(?:\.\d+)?\s*(?:m/s\s*)?"
        r"(?:or|-|\u2013|\u2014)\s*-?\d"
        r"|\bat\s+-?\d+(?:\.\d+)?\s*(?:m/s\s*)?(?:or|to|-|\u2013|\u2014)\s*"
        r"-?\d+(?:\.\d+)?\s*m/s\b"
    )
    # A digit group separator ("1_0"), which the coordinate reader splits:
    # "(1_0, 1)" drove to (0, 1).
    _UNDERSCORE_NUMBER = re.compile(r"\d_\d")
    # A minus written as another dash ("\u22125", en dash, em dash, full-width
    # hyphen-minus): the coordinate reader skips it, so "(\u22125, 0)" drove
    # to (5, 0).
    _DASH_SIGN = re.compile(r"[\u2010-\u2015\u2212\ufe58\ufe63\uff0d]\s*\d")
    # A minus or plus sign with a space before its number ("- 1", "+ 2"): the
    # coordinate reader skips the sign, so "(- 1, 2)" drove to (1, 2). A sign
    # right after a digit or a closing bracket is arithmetic, which
    # _glued_coordinate refuses on its own.
    _SPACED_SIGN = re.compile(r"(?<![\w.)\]}])[-+]\s+\d")
    # A number the coordinate reader would read in part: a base prefix
    # ("0x10", "0b11", "0o7"), two decimal points ("1.5.2", "1..5") or a
    # colon between digits ("2:30"). "(0x10, 1)" drove to (10, 1) and
    # "(1.5.2, 1)" to (5.2, 1).
    _PARTLY_READ_NUMBER = re.compile(
        r"\b0[xbo][0-9a-f]|\d\.\d*\.\d|\d\s*:\s*\d"
    )
    # A coordinate pair as _extract_coordinates reads it, and a digit or an
    # arithmetic sign glued to either of its numbers: "(1 000, 2)" drove to
    # (0, 2), "(3+1, 3)" to (1, 3), "(3-1, 3)" to (-1, 3) and "(2, 3+1)" to
    # (2, 3), because the reader takes only the number next to the comma.
    _COORD_PAIR = re.compile(r"\(?\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*\)?")
    _GLUED_BEFORE = re.compile(r"\d\s*[-+*/x\u00d7^%\u00b7]?\s*$")
    _GLUED_AFTER = re.compile(r"\s*[-+*/x\u00d7^%\u00b7]?\s*\d")
    # A speed with a plus sign ("at speed +0.2", "at +0.2 m/s"): the speed
    # reader skips it, so the drive ran at the default speed.
    _PLUS_SPEED = re.compile(
        r"\bspeed\s*(?:of\s+|[:=]\s*)?\+\s*\d"
        r"|\bat\s+\+\s*\d+(?:\.\d+)?\s*m/s\b"
    )
    # A speed in a form the speed reader skips: a bare number after "at"
    # with no unit ("go to x=3, y=4 at 0.2"), or a speed-like key ("v=0.3",
    # "velocity 0.3"). The drive ran at the default speed. "at" followed by a
    # coordinate pair ("stop at 3, 4", "at 1 -2") or an angle is not a speed.
    _BARE_SPEED = re.compile(
        r"\bat\s+[-+]?\d+(?:\.\d+)?"
        r"(?![\d.]|\s*,?\s*[-+]?\d|\s*m\s*/\s*s\b"
        r"|\s*(?:deg(?:ree)?s?|rad(?:ian)?s?|\u00b0))"
        r"|\b(?:v|vel(?:ocity)?|spd)\s*(?:of\s+|[:=]\s*)?[-+]?\d"
    )
    # A vulgar fraction ("\u00bd") or a superscript or subscript digit
    # ("\u00b2"): the number reader skips them, so "at speed \u00bd" ran at
    # the default speed and "(\u00b23, 1)" drove to (3, 1).
    _ODD_DIGIT = re.compile(
        "[\u00b2\u00b3\u00b9\u00bc-\u00be\u2070-\u209f\u2150-\u215f\u2189]"
    )
    _NUMBER_TRIPLE = re.compile(
        r"-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*-?\d"
    )
    # A list of numbered places rather than one target: "docks 1, 2, and 3",
    # "1, 2 or 3", or a plural noun before a pair ("docks 1, 2", "rooms 3,
    # 4"). The coordinate reader took the first two numbers as (x, y), so
    # "deliver packages to docks 1, 2, and 3" drove to (1, 2).
    _NUMBER_LIST = re.compile(
        r"-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,?\s*(?:and|or|&)\s+-?\d"
    )
    _PLURAL_NUMBERS = re.compile(
        r"\b(?!(?:coordinates|coords|pos|this|is|was|has|its|as|us|plus"
        r"|minus|towards|thus|yes)\b)[a-z]+s\s+-?\d+(?:\.\d+)?\s*,\s*-?\d"
    )

    # Units a task's drive speed may be written in besides m/s, with metres
    # per second per unit: "at 30 cm/s", "at speed 1 km/h". Any other unit
    # (knots, m/h, in/s, fps, ...) is still refused by _OTHER_SPEED_UNIT.
    _SPEED_UNITS = (
        (r"m\s*/\s*sec(?:ond)?|met(?:er|re)s?\s+per\s+sec(?:ond)?", 1.0),
        (r"km\s*/\s*h(?:r|our)?|kmh|kph|(?:km|kilomet(?:er|re)s?)\s+per\s+hour",
         1000 / 3600),
        (r"mph|miles?\s+per\s+hour", 0.44704),
        (r"cm\s*/\s*s(?:ec)?|centimet(?:er|re)s?\s+per\s+second", 0.01),
        (r"mm\s*/\s*s(?:ec)?|millimet(?:er|re)s?\s+per\s+second", 0.001),
        (r"ft\s*/\s*s(?:ec)?|(?:feet|foot)\s+per\s+second", 0.3048),
        (r"m\s*/\s*min(?:ute)?|met(?:er|re)s?\s+per\s+minute", 1 / 60),
    )
    _SPEED_UNIT = "|".join(f"(?:{unit})" for unit, _ in _SPEED_UNITS)

    # A drive speed in the task: "at speed 0.1", "speed: 0.3", "at a speed of
    # 0.2 m/s", "at 0.1 m/s", "at 30 cm/s", "at speed 1 km/h". The number must
    # stand whole ("speed 1e3" is not read as 1).
    # A full stop after the number ends the sentence ("at speed 0.2.").
    _SPEED = re.compile(
        r"\bspeed\s*(?:of\s+|[:=]\s*)?(-?\d+(?:\.\d+)?)(?!\d|\.\d|\s*e\s*[+-]?\d)"
        rf"(?:\s*({_SPEED_UNIT})(?![a-z/]))?"
        r"|\bat\s+(-?\d+(?:\.\d+)?)\s*(?:m/s\b|"
        rf"({_SPEED_UNIT})(?![a-z/]))"
    )

    @classmethod
    def speed_of(cls, found: re.Match[str]) -> float:
        """The speed a :attr:`_SPEED` match names, in m/s.

        A speed in another unit is converted and rounded down to six
        decimals, so the robot never drives faster than the task asked.
        """
        number = found.group(1) if found.group(1) is not None else found.group(3)
        unit = found.group(2) if found.group(1) is not None else found.group(4)
        value = float(number)
        if unit is None:
            return value
        for pattern, factor in cls._SPEED_UNITS:
            if re.fullmatch(pattern, unit):
                if factor == 1.0:
                    return value
                scaled = value * factor
                return math.floor(abs(scaled) * 1e6 + 1e-6) / 1e6 * (-1 if scaled < 0 else 1)
        raise ValueError(f"unknown speed unit {unit!r}")

    @classmethod
    def extract_speed(cls, task: str) -> float | None:
        """The drive speed ``task`` names, in m/s, or None.

        Only the first one counts; :meth:`cannot_read` refuses a task that
        names two different speeds or a negative one.
        """
        found = cls._SPEED.search(task.lower())
        if found is None:
            return None
        return cls.speed_of(found)

    @classmethod
    def _glued_coordinate(cls, text: str) -> bool:
        """True when a coordinate pair has a digit or sign glued to it.

        Checked on the text the coordinate reader sees (speeds taken out).
        """
        seen = cls._SPEED.sub(" ", text)
        for m in cls._COORD_PAIR.finditer(seen):
            if cls._GLUED_BEFORE.search(seen[: m.start(1)]):
                return True
            rest = seen[m.end(2):]
            if not rest.lstrip().startswith(")") and cls._GLUED_AFTER.match(rest):
                return True
        return False

    @classmethod
    def cannot_read(cls, task: str) -> str | None:
        """Say why this planner cannot plan ``task`` as written, or None.

        The rule planner matches keywords and pulls out number pairs. A task
        with a negation, or a number it would read only in part, would be
        planned as something nobody asked for, so it is refused instead.
        """
        text = task.lower()
        if cls._NEGATION.search(text):
            return (
                "Not planned: this task contains a negation ('don't', 'do not', "
                "'never' or 'not') and the rule planner cannot tell what it rules "
                "out, so the robot will not guess. Say only what the robot should "
                "do, like 'go to (3, 3)'."
            )
        if cls._CONDITION.search(text):
            return (
                "Not planned: this task sets a condition ('if', 'unless', "
                "'when', 'until', 'once', 'wait for' ...) that the rule planner "
                "cannot check, so it would drive whether or not the condition "
                "holds, and the robot will not guess. Check the condition "
                "yourself (robot_status), then send only the move, like 'go to "
                "(3, 3)'."
            )
        if cls._EXPONENT_NUMBER.search(text):
            return (
                "Not planned: this task has a number in exponent form (like 1e3) "
                "that the rule planner cannot read whole, so the robot will not "
                "guess a target. Write it out, like 'go to (1000, 2)'."
            )
        if cls._LEADING_POINT.search(text):
            return (
                "Not planned: this task has a number that starts with a decimal "
                "point (like .5), which the rule planner would read without the "
                "point, so the robot will not guess. Write a 0 before the point, "
                "like 'go to (0.5, 1)'."
            )
        if cls._FRACTION.search(text):
            return (
                "Not planned: this task has a fraction (like 1/2) that the rule "
                "planner cannot read, so the robot will not guess. Write it as a "
                "decimal, like 'at 0.5 m/s'."
            )
        if cls._OTHER_LENGTH_UNIT.search(text):
            return (
                "Not planned: this task gives a place in a unit other than metres "
                "(like '(200, 300) cm'), and the rule planner reads every "
                "coordinate as metres, so the robot would drive to the wrong "
                "place. Write it in metres, like 'go to (2, 3)'."
            )
        if cls._DECIMAL_COMMA_SPEED.search(text):
            return (
                "Not planned: this task writes a speed with a decimal comma (like "
                "0,2), which the rule planner would read as 0, so the robot will "
                "not guess. Use a decimal point, like 'at 0.2 m/s'."
            )
        read_units = [m.span() for m in cls._SPEED.finditer(text)]
        unread_units = [
            m.group()
            for found in (
                cls._OTHER_SPEED_UNIT.finditer(text),
                re.finditer(rf"\d\s*(?:{cls._SPEED_UNIT})(?![a-z/])", text),
            )
            for m in found
            if not any(a <= m.start() and m.end() <= b for a, b in read_units)
        ]
        if unread_units and all(
            re.fullmatch(rf"\d\s*(?:{cls._SPEED_UNIT})", unit) for unit in unread_units
        ):
            # A unit it reads, in a wording it does not ("max 3 km/h", "30 or
            # 40 cm/s"): the drive would run at another speed.
            return (
                "Not planned: this task gives a speed in a wording the rule "
                "planner does not read (like 'at most 3 km/h' or '30 or 40 "
                "cm/s'), so the robot will not guess. Write one speed as 'at 30 "
                "cm/s' or 'at speed 0.3'."
            )
        if unread_units:
            return (
                "Not planned: this task gives a speed in a unit the rule planner "
                "does not read (it reads m/s, km/h, mph, cm/s, mm/s, ft/s and "
                "m/min), so the robot will not guess. Give it like 'at 0.2 m/s' "
                "or 'at 30 cm/s'."
            )
        if cls._UNDERSCORE_NUMBER.search(text):
            return (
                "Not planned: this task has a number with an underscore (like "
                "1_0), which the rule planner would read in part, so the robot "
                "will not guess. Write it without one, like 'go to (10, 1)'."
            )
        if cls._TURN_SPEED.search(text):
            return (
                "Not planned: this task gives a turn speed (like 0.5 rad/s), "
                "which the rule planner does not set, so the robot will not turn "
                "at a speed nobody asked for. Call rotate with angle_rad and "
                "speed instead."
            )
        if cls._SPEED_CHOICE.search(text):
            return (
                "Not planned: this task gives a choice or range of speeds (like "
                "'0.1 or 0.2'), and the rule planner would use only one, so the "
                "robot will not guess which. Give one speed, like 'go to (1, 2) "
                "at 0.2 m/s'."
            )
        if cls._DASH_SIGN.search(text):
            return (
                "Not planned: this task has a minus sign or dash the rule planner "
                "does not read (like \u2212 or \u2013), so it would drop the sign "
                "and the robot will not guess. Use the plain hyphen-minus, like "
                "'go to (-5, 0)'."
            )
        if cls._SPACED_SIGN.search(text):
            return (
                "Not planned: this task has a minus or plus sign with a space "
                "before its number (like '- 1'), which the rule planner would "
                "drop, so the robot will not guess. Write the sign next to the "
                "number, like 'go to (-1, 2)'."
            )
        if cls._PARTLY_READ_NUMBER.search(text):
            return (
                "Not planned: this task has a number the rule planner would read "
                "only in part (like 0x10, 1.5.2 or 2:30), so the robot will not "
                "guess a target. Write it as a plain decimal, like "
                "'go to (1.5, 2)'."
            )
        if cls._glued_coordinate(text):
            return (
                "Not planned: this task has a target number the rule planner "
                "would read only in part (like 1 000, 3+1 or 3*2), so the robot "
                "will not guess a target. Write each coordinate as one plain "
                "number, like 'go to (4, 3)'."
            )
        if cls._PLUS_SPEED.search(text):
            return (
                "Not planned: this task writes a speed with a plus sign (like "
                "+0.2), which the rule planner does not read, so the robot will "
                "not run at a speed nobody asked for. Leave the sign out, like "
                "'go to (1, 2) at 0.2 m/s'."
            )
        if cls._ODD_DIGIT.search(text):
            return (
                "Not planned: this task has a fraction sign or a superscript or "
                "subscript digit (like \u00bd or \u00b2) that the rule planner "
                "does not read, so the robot will not guess. Write plain "
                "decimals, like 'go to (3, 1) at 0.5 m/s'."
            )
        if cls._BARE_SPEED.search(cls._SPEED.sub(" ", text)):
            return (
                "Not planned: this task gives a speed the rule planner does not "
                "read (like 'at 0.2' with no unit, or 'v=0.3'), so the robot "
                "would run at the default speed instead. Write it as 'at 0.2 "
                "m/s' or 'at speed 0.2'."
            )
        read = [m.span() for m in cls._SPEED.finditer(text)]
        unread = cls._HEDGED_SPEED.search(text) or any(
            not any(a <= m.start() and m.end() <= b + 6 for a, b in read)
            for m in cls._MPS_NUMBER.finditer(text)
        )
        if unread:
            return (
                "Not planned: this task gives a speed in a wording the rule "
                "planner does not read (like 'at most 0.2 m/s'), so the robot "
                "would run at the default speed instead. Write it as 'at 0.2 "
                "m/s' or 'at speed 0.2'."
            )
        if cls._NUMBER_LIST.search(text) or cls._PLURAL_NUMBERS.search(text):
            return (
                "Not planned: this task names places by a list of numbers (like "
                "'docks 1, 2, and 3'), and the rule planner would read the first "
                "two as one (x, y) target, so the robot will not guess. Give each "
                "target as a coordinate pair, like 'go to (1, 2)'."
            )
        if cls._NUMBER_TRIPLE.search(text):
            return (
                "Not planned: this task gives three or more numbers for one "
                "target, and the rule planner reads only x and y, so the robot "
                "will not guess which to drop. Give one (x, y) pair, like "
                "'go to (1, 2)'."
            )
        speeds = {cls.speed_of(m) for m in cls._SPEED.finditer(text)}
        if len(speeds) > 1:
            return (
                "Not planned: this task names more than one speed, and the rule "
                "planner would use only one, so the robot will not guess which. "
                "Give one speed, like 'go to (1, 2) at 0.2 m/s'."
            )
        if speeds and min(speeds) < 0:
            return (
                "Not planned: this task names a negative speed. Give a speed above "
                "0 m/s, like 'go to (1, 2) at 0.2 m/s'."
            )
        if speeds and min(speeds) == 0:
            # A drive at 0 m/s is refused by move_to; here it used to plan the
            # drive and run it, and on Nav2 a limit of 0 means no limit.
            return (
                "Not planned: this task names a speed of 0, which does not stop "
                "the robot. Give a speed above 0 m/s, like 'go to (1, 2) at 0.2 "
                "m/s', or ask it to stop."
            )
        return None

    # "rotate" or "turn" with an angle in degrees or radians: "rotate 90
    # degrees", "turn right 45 deg", "rotate 1.57 rad", "turn 90°".
    _TURN_WORD = re.compile(r"\b(?:rotate|turn)\b")
    _ANGLE = re.compile(
        r"(-?\d+(?:\.\d+)?)\s*(degrees?|degs?|°|radians?|rads?)(?![a-z])"
    )
    _CLOCKWISE = re.compile(r"\bright\b|(?<![a-z])clockwise\b")
    _COUNTERCLOCKWISE = re.compile(r"\bleft\b|\b(?:counter|anti)[- ]?clockwise\b")

    @classmethod
    def extract_angle(cls, task: str) -> float | None:
        """The turn ``task`` asks for, in radians (positive = left), or None.

        Only a number with a unit counts: "turn left" has no angle, and the
        planner must not guess one. "right" or "clockwise" turn the other way.
        """
        text = task.lower()
        if not cls._TURN_WORD.search(text):
            return None
        found = cls._ANGLE.search(text)
        if found is None:
            return None
        value = float(found.group(1))
        if found.group(2).startswith(("deg", "°")):
            value = math.radians(value)
        directions = cls.turn_directions(text)
        if directions == {"right"}:
            value = -abs(value)
        elif directions == {"left"}:
            value = abs(value)
        return value

    @classmethod
    def turn_directions(cls, task: str) -> set[str]:
        """The turn directions ``task`` names: "left", "right", both or none.

        "counterclockwise", "anti-clockwise" and "anti clockwise" are left;
        the "clockwise" inside them is not also read as right.
        """
        text = task.lower()
        found = set()
        if cls._COUNTERCLOCKWISE.search(text):
            found.add("left")
        if cls._CLOCKWISE.search(cls._COUNTERCLOCKWISE.sub(" ", text)):
            found.add("right")
        return found

    @classmethod
    def is_status_ask(cls, task: str) -> bool:
        """True when ``task`` asks for the robot's status."""
        text = task.lower()
        status_words = next(
            words for words, steps in cls.TASK_PATTERNS
            if steps and steps[0]["skill_id"] == "report_status"
        )
        return any(word in text for word in status_words)

    @classmethod
    def is_pick_ask(cls, task: str) -> bool:
        """True when ``task`` asks to pick something up."""
        text = task.lower()
        pick_words = next(
            words for words, steps in cls.TASK_PATTERNS
            if [s["skill_id"] for s in steps] == ["navigate_to", "pick_object"]
        )
        return any(word in text for word in pick_words)

    # Words before a delivery's only place that make it the drop-off: "deliver
    # ... (5, 1)", or something carried "to" it ("bring the box to (5, 1)").
    _DROP_OFF = re.compile(
        r"\bdeliver|\b(?:packages?|bring|transport|carry)\b.*\bto\b", re.DOTALL
    )
    # A pick-up place given in words: "from the shelf", not "from here".
    _PICK_UP_ELSEWHERE = re.compile(r"\bfrom\b(?!\s+(?:here|where)\b)")

    @classmethod
    def one_place_delivery(cls, task: str) -> bool | None:
        """Whether the only place a delivery names is clearly its drop-off.

        None when ``task`` is not a delivery that names exactly one place. True
        for "deliver the package to (5, 1)": the pick-up is where the robot is.
        False for "pick up the package at (1, 2)" or "bring the box from
        (1, 2)", where that place is, or may be, the pick-up.
        """
        text = cls._SPEED.sub(" ", task.lower())
        if not any(word in text for word in cls.TASK_PATTERNS[0][0]):
            return None
        places = list(re.finditer(cls._PLACE_PAIR, text))
        if len(places) != 1:
            return None
        before, after = text[: places[0].start()], text[places[0].end():]
        return (
            cls._DROP_OFF.search(before) is not None
            and cls._PICK_UP_ELSEWHERE.search(text) is None
            and re.match(r"\s*to\b", after) is None   # "... at (1, 2) to the dock"
        )

    # What makes the place after it the drop-off: "to", or a word for handing over.
    _HAND_OVER = re.compile(
        r"\bto\b(?!\s+(?:pick|collect|fetch|get|grab)\b)"
        r"|\b(?:deliver|bring|carry|transport|unload)"
        r"|\b(?:drop|dropping|put|putting|place|placing|leave|leaving|set|setting)"
        r"\s+(?:it|them|this|that|the|off|down)\b"
    )
    # What makes the place after it the pick-up.
    _COLLECT = re.compile(r"\bfrom\b|\bpick(?:ed|ing)?\b|\b(?:collect|fetch)")
    # A first place given as a target: "to (5, 1)", "to the desk at (5, 1)", "for
    # (5, 1)"; not "to pick up the box at (1, 1)".
    _FIRST_IS_TARGET = re.compile(
        r"\b(?:to|for)(?:\s+(?!(?:from|to|for|pick|collect|fetch|get|grab|take"
        r"|deliver|bring|carry|transport)\b)\w+){0,4}\s*$"
    )

    @classmethod
    def pick_up_not_first(cls, task: str) -> bool:
        """True when a delivery names two places and the first is not its pick-up.

        The planner picks up at the first place and drops off at the last, so
        "deliver the package to (5, 1) from (1, 1)" would run the wrong way round.
        """
        text = cls._SPEED.sub(" ", task.lower())
        if not any(word in text for word in cls.TASK_PATTERNS[0][0]):
            return False
        places = list(re.finditer(cls._PLACE_PAIR, text))
        if len(places) < 2:
            return False
        ends = cls._extract_coordinates(text)
        if ends[0] == ends[-1]:
            return False
        between = text[places[0].end(): places[-1].start()]
        hand_overs = list(cls._HAND_OVER.finditer(between))
        if cls._COLLECT.search(between, hand_overs[-1].end() if hand_overs else 0):
            return True
        return not hand_overs and bool(
            cls._FIRST_IS_TARGET.search(text[: places[0].start()])
        )

    # A way back with no place of its own: "and come back", "then return",
    # "and back", "go home", "back to the start".
    _RETURN_LEG = re.compile(
        r"\b(?:come|go|drive|head|get|walk|move|turn)\s+back\b"
        r"|\breturn(?:s|ing)?\b"
        r"|\b(?:and|then)\s+back\b"
        r"|\b(?:go|come|head|drive|back)\s+home\b"
        r"|\bround[- ]trip\b"
    )

    @classmethod
    def drops_return_leg(cls, task: str) -> bool:
        """True when ``task`` names a place, then asks to come back with no place.

        The planner drives to the places a task names, one per step, so in
        "go to (1, 1) and come back" the way back has no target and would be
        dropped. A way back that names its place ("then return to (0, 0)")
        is a second target, which the many-targets check handles; a way back
        alone ("return to base") names no place at all.
        """
        text = task.lower()
        found = cls._RETURN_LEG.search(text)
        if found is None:
            return False
        before = cls._extract_coordinates(text[: found.start()])
        after = cls._extract_coordinates(text[found.end():])
        return bool(before) and not after

    # What joins a further step to a drive: "then", "and", "after that",
    # "next", a comma, a semicolon or a full stop.
    _NEXT_STEP = re.compile(
        r"\b(?:then|and|after\s+that|afterwards?|next|also)\b|[,;.]"
    )
    # Words that may start what follows a drive without asking for a step the
    # planner drops: a stop, a status report (the drive already reports where
    # the robot is), a manner or a courtesy.
    _AFTER_DRIVE_OK = frozenset({
        "stop", "halt", "freeze", "report", "status", "tell", "where", "what",
        "please", "thanks", "thank", "ok", "okay", "at", "with", "slowly",
        "carefully", "safely", "gently", "now", "immediately",
    })
    # A place, as _extract_coordinates reads one: "(1, 2)" or "1, 2".
    _PLACE_PAIR = r"\(?\s*-?\d+\.?\d*\s*,\s*-?\d+\.?\d*\s*\)?"
    # A delivery plans the drop-off itself.
    _PLACE_WORDS = frozenset({"place", "put", "drop", "leave", "set", "unload"})

    @classmethod
    def dropped_action_after_drive(cls, task: str) -> str | None:
        """The step ``task`` asks for after its last place that no plan makes.

        The planner plans the first kind of task it recognises, so in "go to
        (1, 1) then wait 5 seconds" or "go to (1, 1) and take a photo" it
        plans the drive and drops the rest with no word. Returns the first
        word of that dropped step, or None when nothing after the last place
        asks for a step it does not make ("and stop", "then report status",
        "please" and a speed are fine).
        """
        text = task.lower()
        places = list(re.finditer(cls._PLACE_PAIR, text))
        if not places:
            return None
        tail = text[places[-1].end():]
        delivery = any(word in text for word in cls.TASK_PATTERNS[0][0])
        joins = list(cls._NEXT_STEP.finditer(tail))
        for join in joins:
            rest = tail[join.end():]
            words = re.findall(r"[a-z]+", rest.split(".")[0])
            # Skip the joining words themselves: "and then wait".
            while words and words[0] in {"then", "and", "after", "that",
                                         "afterwards", "afterward", "next", "also"}:
                words.pop(0)
            if not words:
                continue
            first = words[0]
            if first in cls._AFTER_DRIVE_OK:
                continue
            if delivery and first in cls._PLACE_WORDS:
                continue
            return first
        return None

    # The rest of a task once everything the plan used is taken away must be
    # empty; see unread_word. These are the parts a plan uses.
    _OBJECT_STOP = (
        r"(?:to|at|from|and|then|on|onto|in|into|of|off|near|nearly|nearby|next|almost"
        r"|around|about|beside|behind|past|beyond|between|above|below|under|over"
        r"|within|before|after|than|with|without|by|via|for|left|right|front"
        r"|twice|thrice|once|again|times|only|except|instead|maybe|perhaps|later"
        r"|tomorrow|today|tonight|soon|slow|slowly|slower|fast|faster|quickly"
        r"|carefully|gently|safely|backwards?|reverse|go|move|drive|navigate|pick"
        r"|grab|deliver|bring|carry|transport|place|put|drop|stop|wait|rotate|turn)"
    )
    # Up to four words that name a thing or a place: "the red box".
    _NAME = rf"(?:(?!{_OBJECT_STOP}\b)\w[\w'\u2019-]*\s+){{0,3}}(?!{_OBJECT_STOP}\b)\w[\w'\u2019-]*"
    _USED_PARTS = tuple(re.compile(part) for part in (
        # A task sent as JSON: {"task": "go to (2, 3)"}.
        r"[\"']task[\"']\s*:",
        # The place: "to the desk at (1, 1)", "from position (1, 2)", "(2, 3) m".
        rf"\b(?:to|at|from)\s+(?:{_NAME}\s*,?\s*)?(?:\bat\s*)?{_PLACE_PAIR}"
        r"(?:\s*(?:in\s+)?m(?:et(?:er|re)s?)?\b)?",
        rf"{_PLACE_PAIR}(?:\s*(?:in\s+)?m(?:et(?:er|re)s?)?\b)?",
        r"\bfrom\s+(?:here|where\s+(?:you|it)(?:\s+(?:are|is)|['\u2019]re))\b",
        # The drive.
        r"\b(?:go|move|drive|navigate)\b",
    ))
    _USED_IN_HANDLING = tuple(re.compile(part) for part in (
        # The object, with its verb.
        r"\b(?:pick(?:\s+up)?|grab|grasp|get|collect|fetch|take|deliver|bring|carry"
        r"|transport)\b"
        rf"(?:\s+(?!(?:here|there|up)\b){_NAME})?(?:\s+(?:up|here|there)\b)?",
        r"\b(?:drop|put|place|leave|set|unload)\b"
        rf"(?:\s+(?:off|down)\b)?(?:\s+(?!(?:here|there|down)\b){_NAME})?"
        rf"(?:\s+(?:off|down|here|there)\b)?(?:\s+(?:on|onto|in|into)\s+{_NAME})?",
    ))
    _USED_IN_TURN = tuple(re.compile(part) for part in (
        r"\b(?:rotate|turn)\b(?:\s+(?:yourself|around)\b)?",
        r"(?:\bby\s+)?(?<![\w.])-?\d+(?:\.\d+)?\s*(?:degrees?|degs?|\u00b0|radians?|rads?)(?![a-z])",
        r"\b(?:counter|anti)[- ]?clockwise\b|\bclockwise\b",
        r"\b(?:to\s+(?:the|your)\s+)?(?:left|right)\b",
        r"\b(?:in\s+place|on\s+the\s+spot)\b",
    ))
    # Words that ask for nothing more than the plan already does.
    _HARMLESS = tuple(re.compile(part) for part in (
        r"\b(?:can|could|would|will)\s+you\b",
        r"\b(?:i\s+want|i\s+need|i['\u2019]?d\s+like|i\s+would\s+like)\s+(?:you|the\s+robot)\s+to\b",
        r"\blet['\u2019]?s\b|\bthank\s+you\b|\bafter(?:\s+that|wards?)\b",
        r"\b(?:please|thanks|robot|hey|hi|hello|ok|okay|now|immediately|just"
        r"|the|a|an|to|at|from|and|then|next|also|with)\b",
    ))
    # After the last place or turn: "then stop", "and report status".
    _THEN_STOP = re.compile(
        r"\b(?:stop|halt|freeze)\b(?:\s+there\b)?"
        r"|\breport(?:\s+back)?\b(?:\s+(?:your|the|its)\b)?(?:\s+(?:status|position)\b)?"
        r"|\btell\s+me\s+(?:where\s+you\s+are|(?:your|the)\s+(?:status|position))\b"
        r"|\bstatus\b"
    )
    _MANNER = re.compile(
        r"(?:slow(?:ly|er)?|careful(?:ly)?|gent(?:ly|le)|quick(?:ly)?|fast(?:er)?)"
    )
    # What the checks on unused words cover; a stop is never refused for its wording.
    _MOTION_SKILLS = ("navigate_to", "pick_object", "place_object", "rotate")

    @classmethod
    def unread_word(cls, task: str, skills: list[str]) -> str | None:
        """The first word of ``task`` that its plan makes no use of, or None.

        ``skills`` are the plan's skill ids. The planner matches keywords, so
        "pretend to go to (1, 1)" and "go to (1, 1) twice" planned the plain
        drive. This takes away what the plan used (the verb, the places, the
        speed, the angle, the object) and a short list of harmless words; a
        word that is left would be dropped without a word. A plan that moves
        nothing, or runs a skill of the caller's own, is not checked.
        """
        if not any(skill in cls._MOTION_SKILLS for skill in skills):
            return None
        # Each part taken away leaves a full stop, so that the words around it
        # never join into a phrase nobody wrote.
        text = task.lower().replace("_", " ")
        text = re.sub(
            rf"(?:\b(?:at|with)\s+)?(?:\ba\s+)?(?:{cls._SPEED.pattern})", " . ", text
        )
        text = re.sub(rf"(?<!\w)(?:{cls._SPEED_UNIT}|m\s*/\s*s)(?![a-z/])", " . ", text)
        ends = [m.end() for pattern in (cls._PLACE_PAIR, cls._ANGLE.pattern)
                for m in re.finditer(pattern, text)]
        tail = max(ends, default=len(text))
        text = text[:tail] + cls._THEN_STOP.sub(" . ", text[tail:])
        used = cls._USED_PARTS
        if "pick_object" in skills or "place_object" in skills:
            used += cls._USED_IN_HANDLING
        if "rotate" in skills:
            used += cls._USED_IN_TURN
        for part in used + cls._HARMLESS:
            text = part.sub(" . ", text)
        left = re.search(r"\w[\w'\u2019-]*", text)
        return left.group() if left else None

    @classmethod
    def unread_reason(cls, word: str) -> str:
        """The refusal for a task with a ``word`` the planner did not use."""
        if cls._MANNER.fullmatch(word):
            hint = "To set how fast it drives, give a speed, like 'go to (1, 2) at 0.2 m/s'."
        else:
            hint = "Say only what it should do, like 'go to (1, 2)' or 'rotate 90 degrees'."
        return (
            f"Not planned: the rule planner does not know what to do with '{word}' in "
            f"this task, and it will not move the robot and leave a word out. {hint}"
        )

    def plan(self, task: str, available_skills: list[dict[str, Any]],
             capabilities: list[str]) -> list[dict[str, Any]]:
        task_lower = task.lower()

        # A task this planner would misread gets no plan at all.
        reason = self.cannot_read(task)
        if reason is not None:
            logger.warning("RuleBasedProvider: not planning %r: %s", task, reason)
            return []

        # Check caller-supplied regex patterns first (highest priority).
        for pattern, skill_id in self._extra_patterns:
            if re.search(pattern, task_lower):
                logger.info(
                    "RuleBasedProvider: custom pattern %r matched %r → %s",
                    pattern, task, skill_id,
                )
                return [{"skill_id": skill_id, "parameters": {}}]

        # "head to ...", "return to ..." and the like are a drive, as "go to ...".
        task = self.drive_request(task)
        task_lower = task.lower()

        # Try to extract coordinates from the task; a speed is not one.
        coords = self._extract_coordinates(self._SPEED.sub(" ", task_lower))
        speed = self.extract_speed(task)

        for keywords, plan_template in self.TASK_PATTERNS:
            if any(kw in task_lower for kw in keywords):
                # Deep-copy and inject extracted coordinates
                plan = [dict(step) for step in plan_template]
                for step in plan:
                    step["parameters"] = dict(step["parameters"])

                if coords:
                    # Inject coordinates into navigate_to steps
                    nav_steps = [s for s in plan if s["skill_id"] == "navigate_to"]
                    if len(nav_steps) >= 2 and len(coords) >= 2:
                        # First nav = pickup, second nav = delivery
                        nav_steps[-1]["parameters"].update(coords[-1])
                        if len(coords) > 1:
                            nav_steps[0]["parameters"].update(coords[0])
                    elif nav_steps and coords:
                        nav_steps[-1]["parameters"].update(coords[-1])

                # A speed the task names is the speed of every drive.
                if speed is not None:
                    for step in plan:
                        if step["skill_id"] == "navigate_to":
                            step["parameters"]["speed"] = speed

                # Extract room references
                rooms = self._extract_rooms(task_lower)
                if rooms:
                    nav_steps = [s for s in plan if s["skill_id"] == "navigate_to"]
                    for i, room in enumerate(rooms):
                        if i < len(nav_steps):
                            nav_steps[i]["parameters"]["room"] = room

                logger.info("RuleBasedProvider: planned %d steps for %r", len(plan), task)
                return plan

        # A turn with a stated angle: "rotate 90 degrees", "turn right 45 deg".
        angle = self.extract_angle(task)
        if angle is not None:
            logger.info("RuleBasedProvider: rotate %.4f rad for %r", angle, task)
            return [{"skill_id": "rotate", "parameters": {"angle_rad": angle}}]

        # Fallback: check available_skills catalog for a name/description match
        match = self._match_available_skill(task_lower, available_skills)
        if match is not None:
            logger.info(
                "RuleBasedProvider: matched catalog skill %r for %r",
                match["skill_id"], task,
            )
            return [{"skill_id": match["skill_id"], "parameters": dict(match.get("parameters", {}))}]

        # Last resort: just report status
        logger.warning("RuleBasedProvider: no matching pattern for %r, returning status", task)
        return [{"skill_id": "report_status", "parameters": {}}]

    # What may stand before the verb of a request: nothing, punctuation, or a
    # word as in "please place ...", "then pick ...", "I want you to pick ...".
    _ASKS = r"(?:^|[^\w\s-]|\b(?:please|and|then|now|to|you|we|let'?s|just|robot))\s*"

    @classmethod
    def _asks_for_built_in(cls, skill_id: str, task_lower: str) -> bool:
        """True when ``task_lower`` asks for the built-in ``skill_id`` by name.

        Words from a built-in's description are not a request for it: "drop
        the object" and "go near (1, 1)" used to run pick_object, because its
        description has "object" and "near" in it. Nor is its name inside
        another word or phrase ("replace", "stay in place"). These skills act
        where the robot is, so a task that names a place is not one either:
        "pick the box at (1, 1)" closed the gripper without driving there.
        """
        if cls._extract_coordinates(cls._SPEED.sub(" ", task_lower)):
            return False
        verb, *rest = skill_id.split("_")
        task_lower = task_lower.replace("_", " ")  # "place_object" is a request too
        # "move" without a target is still a drive, refused later for having none.
        verbs = "navigate|move" if skill_id == "navigate_to" else re.escape(verb)
        if not re.search(rf"{cls._ASKS}(?:{verbs})\b", task_lower):
            return False
        # "pick the cup" names the object; "run to the door" is not run_policy.
        return all(
            word in ("object", "to") or re.search(rf"\b{re.escape(word)}\b", task_lower)
            for word in rest
        )

    @classmethod
    def _match_available_skill(
        cls, task_lower: str, available_skills: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        """Find the best matching skill from the catalog by name/description keywords.

        A built-in skill must be asked for by name; see _asks_for_built_in.
        """
        best: dict[str, Any] | None = None
        best_score = 0
        for skill in available_skills:
            score = 0
            sid = skill.get("skill_id", "")
            if sid in BUILTIN_SKILLS and not cls._asks_for_built_in(sid, task_lower):
                continue
            name = skill.get("name", "").lower()
            desc = skill.get("description", "").lower()
            # Tokenise the skill name/id into keywords
            tokens = set(sid.replace("_", " ").split()) | set(name.split())
            for token in tokens:
                if len(token) >= 3 and token in task_lower:
                    score += 1
            # Also check if description words appear in the task
            for word in desc.split():
                if len(word) >= 4 and word in task_lower:
                    score += 1
            if score > best_score:
                best_score = score
                best = skill
        return best if best_score > 0 else None

    @staticmethod
    def _extract_coordinates(text: str) -> list[dict[str, float]]:
        """Pull (x, y) coordinate pairs from text."""
        coords = []
        # Match patterns like "x=2 y=3" or "(2, 3)" or "2.0, 3.0"
        pattern = r'\(?\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*\)?'
        for match in re.finditer(pattern, text):
            coords.append({"x": float(match.group(1)), "y": float(match.group(2))})
        return coords

    @staticmethod
    def _extract_rooms(text: str) -> list[str]:
        """Pull room references from text."""
        rooms = []
        pattern = r'room\s+([a-zA-Z0-9]+)'
        for match in re.finditer(pattern, text, re.IGNORECASE):
            rooms.append(match.group(1))
        return rooms


# ---------------------------------------------------------------------------
# LLM-based provider (requires litellm or API key)
# ---------------------------------------------------------------------------

# The litellm calls below send no temperature: newer Claude and GPT models take
# only their default, and litellm refuses any other value before it sends the call.

_PLAN_MAX_TOKENS = DEFAULT_MAX_TOKENS


def _empty_answer_error(model: str, finish_reason: str | None) -> RuntimeError:
    """The error for a model that answered without any text."""
    detail = ""
    if finish_reason == "length":
        detail = f": it used all {_PLAN_MAX_TOKENS} tokens before it wrote a plan"
    elif finish_reason:
        detail = f" (finish_reason: {finish_reason})"
    return RuntimeError(f"model {model} returned an empty answer{detail}")


def _completion(litellm: Any, model: str, **kwargs: Any) -> Any:
    """litellm.completion(), with a model the provider does not know named as such."""
    try:
        return litellm.completion(model=model, **kwargs)
    except Exception as exc:
        message = model_not_found(exc, model)
        if message is None:
            raise
        raise RuntimeError(message) from exc


class LLMProvider(AgentProvider):
    """
    LLM-backed planner using litellm for model-agnostic access.

    Supports OpenAI, Anthropic, local models, etc.
    Set the model via the 'model' parameter, e.g.:
        - "gpt-6-luna"
        - "claude-sonnet-5-5"
        - "ollama/llama3"
    """

    SYSTEM_PROMPT = """You are a robot task planner for the APYROBO framework.

Given a natural language task description, you must create a plan as a JSON array.
Each step in the plan is an object with:
- "skill_id": one of the available skill IDs
- "parameters": a dict of parameters for that skill

Available skills: {skills}
Robot capabilities: {capabilities}

Rules:
- Only use skills that match the robot's capabilities
- Order matters: skills execute sequentially
- Include navigate_to before pick/place if the robot needs to move first
- If the task is impossible with available capabilities, return an empty array []

Respond ONLY with a JSON array. No explanation, no markdown."""

    def __init__(self, model: str = DEFAULT_OPENAI_MODEL) -> None:
        self._model = model

    @property
    def model(self) -> str:
        return self._model

    def plan(self, task: str, available_skills: list[dict[str, Any]],
             capabilities: list[str]) -> list[dict[str, Any]]:
        try:
            import litellm
            quiet_litellm(litellm)
        except ImportError as exc:
            raise RuntimeError(
                "litellm is required for LLMProvider. "
                "Install it with: pip install 'apyrobo[llm]'"
            ) from exc

        system = self.SYSTEM_PROMPT.format(
            skills=json.dumps(available_skills, indent=2),
            capabilities=json.dumps(capabilities),
        )

        response = _completion(
            litellm,
            self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": task},
            ],
            max_tokens=_PLAN_MAX_TOKENS,
        )

        choice = response.choices[0]
        raw = (choice.message.content or "").strip()
        if not raw:
            raise _empty_answer_error(self._model, getattr(choice, "finish_reason", None))
        # Strip markdown fences if present
        raw = re.sub(r'^```json\s*', '', raw)
        raw = re.sub(r'\s*```$', '', raw)

        try:
            plan = json.loads(raw)
            if not isinstance(plan, list):
                raise ValueError("Plan must be a JSON array")
            return plan
        except (json.JSONDecodeError, ValueError) as e:
            logger.error("LLM returned invalid plan: %s — raw: %s", e, raw)
            return []

    def stream_plan(self, task: str, available_skills: list[dict[str, Any]],
                    capabilities: list[str]) -> Generator[dict[str, Any], None, None]:
        """
        IN-03: Stream plan steps as they are generated.

        Yields individual skill steps as the LLM streams its response.
        """
        try:
            import litellm
            quiet_litellm(litellm)
        except ImportError as exc:
            raise RuntimeError(
                "litellm is required for streaming. "
                "Install it with: pip install 'apyrobo[llm]'"
            ) from exc

        system = self.SYSTEM_PROMPT.format(
            skills=json.dumps(available_skills, indent=2),
            capabilities=json.dumps(capabilities),
        )

        response = _completion(
            litellm,
            self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": task},
            ],
            max_tokens=_PLAN_MAX_TOKENS,
            stream=True,
        )

        # Accumulate chunks and yield each step once its JSON object is whole.
        # A step holds a nested "parameters" object, so the decoder (not a
        # regex) finds where the step ends.
        decoder = json.JSONDecoder()
        buffer = ""
        answered = False
        finish_reason: str | None = None
        for chunk in response:
            delta = chunk.choices[0].delta
            finish_reason = getattr(chunk.choices[0], "finish_reason", None) or finish_reason
            if hasattr(delta, "content") and delta.content:
                buffer += delta.content
                answered = answered or bool(delta.content.strip())

            # Take every complete step object off the front of the buffer
            while True:
                start = buffer.find("{")
                if start < 0:
                    break
                try:
                    step, end = decoder.raw_decode(buffer, start)
                except json.JSONDecodeError:
                    break  # the object is not whole yet
                buffer = buffer[end:]
                if isinstance(step, dict) and "skill_id" in step:
                    yield step

        if not answered:
            raise _empty_answer_error(self._model, finish_reason)


# ---------------------------------------------------------------------------
# IN-05: Tool-calling LLM provider
# ---------------------------------------------------------------------------

class ToolCallingProvider(AgentProvider):
    """
    IN-05: LLM provider that uses function/tool calling instead of JSON-in-text.

    Uses litellm's tool_call support to have the LLM invoke structured
    skill functions rather than generating raw JSON.
    """

    def __init__(self, model: str = DEFAULT_OPENAI_MODEL) -> None:
        self._model = model

    @property
    def model(self) -> str:
        return self._model

    def _build_tools(self, available_skills: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert skill definitions into OpenAI-style tool definitions."""
        tools = []
        for skill in available_skills:
            # Build parameter schema from skill parameters
            properties = {}
            required = []
            params = skill.get("parameters", {})
            for pname, pval in params.items():
                if isinstance(pval, float):
                    properties[pname] = {"type": "number", "description": f"Parameter {pname}"}
                elif isinstance(pval, int):
                    properties[pname] = {"type": "integer", "description": f"Parameter {pname}"}
                elif isinstance(pval, str):
                    properties[pname] = {"type": "string", "description": f"Parameter {pname}"}
                else:
                    properties[pname] = {"type": "string", "description": f"Parameter {pname}"}

            # Common parameters for known skills
            if skill["skill_id"] == "navigate_to":
                properties = {
                    "x": {"type": "number", "description": "Target x coordinate"},
                    "y": {"type": "number", "description": "Target y coordinate"},
                    "speed": {"type": "number", "description": "Movement speed (optional)"},
                }
                required = ["x", "y"]
            elif skill["skill_id"] == "rotate":
                properties = {
                    "angle_rad": {"type": "number", "description": "Rotation angle in radians"},
                    "speed": {"type": "number", "description": "Rotation speed (optional)"},
                }
                required = ["angle_rad"]

            tools.append({
                "type": "function",
                "function": {
                    "name": skill["skill_id"],
                    "description": skill.get("description", f"Execute {skill['skill_id']}"),
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                    },
                },
            })
        return tools

    def plan(self, task: str, available_skills: list[dict[str, Any]],
             capabilities: list[str]) -> list[dict[str, Any]]:
        try:
            import litellm
            quiet_litellm(litellm)
        except ImportError as exc:
            raise RuntimeError(
                "litellm is required for ToolCallingProvider. "
                "Install it with: pip install 'apyrobo[llm]'"
            ) from exc

        tools = self._build_tools(available_skills)

        system = (
            "You are a robot task planner. Given a task, call the appropriate "
            "skill functions in order. Available capabilities: "
            + json.dumps(capabilities)
        )

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": task},
        ]

        # Try with tool_choice='auto'; fall back if model doesn't support it
        try:
            response = _completion(
                litellm,
                self._model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
            )
        except litellm.exceptions.BadRequestError:
            logger.warning(
                "ToolCallingProvider: model %s does not support tool_choice, "
                "falling back to text mode",
                self._model,
            )
            return self._plan_from_text(task, available_skills, capabilities, messages)

        # Extract tool calls from response
        plan = self._extract_tool_calls(response)

        # If model returned text instead of tool calls, parse as fallback
        if not plan:
            content = getattr(response.choices[0].message, "content", "") or ""
            if content.strip():
                logger.warning(
                    "ToolCallingProvider: model returned text instead of tool calls, "
                    "attempting text parse fallback",
                )
                plan = self._parse_text_plan(content)

        return plan

    def _extract_tool_calls(self, response: Any) -> list[dict[str, Any]]:
        """Extract skill steps from tool call response."""
        plan = []
        msg = response.choices[0].message
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                try:
                    params = json.loads(tc.function.arguments) if tc.function.arguments else {}
                except json.JSONDecodeError:
                    params = {}
                plan.append({
                    "skill_id": tc.function.name,
                    "parameters": params,
                })
        return plan

    def _plan_from_text(
        self, task: str, available_skills: list[dict[str, Any]],
        capabilities: list[str], messages: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        """Retry as text-only when tool calling is not supported."""
        import litellm
        quiet_litellm(litellm)

        skill_names = [s["skill_id"] for s in available_skills]
        text_messages = messages + [{
            "role": "system",
            "content": (
                "Respond ONLY with a JSON array of skill steps. "
                "Each element must have \"skill_id\" and \"parameters\". "
                f"Available skills: {json.dumps(skill_names)}"
            ),
        }]

        response = _completion(
            litellm,
            self._model,
            messages=text_messages,
        )
        content = getattr(response.choices[0].message, "content", "") or ""
        return self._parse_text_plan(content)

    @staticmethod
    def _parse_text_plan(text: str) -> list[dict[str, Any]]:
        """Parse a JSON plan from free-form text content."""
        # Try to find a JSON array in the text
        text = text.strip()

        # Try direct parse first
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [
                    {"skill_id": step.get("skill_id", ""), "parameters": step.get("parameters", {})}
                    for step in parsed
                    if isinstance(step, dict) and step.get("skill_id")
                ]
        except (json.JSONDecodeError, ValueError):
            pass

        # Try extracting JSON array from markdown code blocks or surrounding text
        match = re.search(r'\[.*\]', text, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group())
                if isinstance(parsed, list):
                    return [
                        {"skill_id": step.get("skill_id", ""), "parameters": step.get("parameters", {})}
                        for step in parsed
                        if isinstance(step, dict) and step.get("skill_id")
                    ]
            except (json.JSONDecodeError, ValueError):
                pass

        return []


# ---------------------------------------------------------------------------
# IN-06: Multi-turn planning provider
# ---------------------------------------------------------------------------

class ClarificationNeeded(Exception):
    """Raised when the agent needs clarification before planning."""

    def __init__(self, question: str, options: list[str] | None = None) -> None:
        self.question = question
        self.options = options or []
        super().__init__(question)


class MultiTurnProvider(AgentProvider):
    """
    IN-06: Provider that asks a clarifying question before planning a vague task.

    When the task is ambiguous, raises ClarificationNeeded with a question.
    The caller should answer and retry with the clarified task. A clear task
    goes to the inner provider, the rule planner unless one is given.
    """

    # Keywords that suggest ambiguity
    AMBIGUOUS_INDICATORS = [
        "somewhere", "something", "anything", "maybe",
        "some", "any", "it", "that", "there",
    ]

    def __init__(self, inner_provider: AgentProvider | None = None) -> None:
        self._inner = inner_provider or RuleBasedProvider()
        self._context: list[dict[str, str]] = []
        self._max_turns = 3

    def plan(self, task: str, available_skills: list[dict[str, Any]],
             capabilities: list[str]) -> list[dict[str, Any]]:
        """
        Plan with clarification support.

        If the task is ambiguous, raises ClarificationNeeded.
        """
        # Check for ambiguity
        if self._needs_clarification(task):
            question, options = self._generate_question(task, available_skills)
            raise ClarificationNeeded(question, options)

        # Task is clear enough — delegate to inner provider
        return self._inner.plan(task, available_skills, capabilities)

    def plan_with_answer(self, original_task: str, answer: str,
                         available_skills: list[dict[str, Any]],
                         capabilities: list[str]) -> list[dict[str, Any]]:
        """Continue planning with an answer to a clarification question."""
        # Augment the task with the answer
        augmented = f"{original_task} (clarification: {answer})"
        self._context.append({"task": original_task, "answer": answer})
        return self._inner.plan(augmented, available_skills, capabilities)

    def _needs_clarification(self, task: str) -> bool:
        """Check if the task is ambiguous."""
        task_lower = task.lower()

        # Don't keep asking — max turns
        if len(self._context) >= self._max_turns:
            return False

        # Check for ambiguous indicators
        words = task_lower.split()
        ambiguous_count = sum(1 for w in words if w in self.AMBIGUOUS_INDICATORS)

        # Ambiguous if >20% of words are vague, or task is very short
        if len(words) <= 2 and not any(
            kw in task_lower for kw in ["stop", "halt", "status", "report"]
        ):
            return True

        return ambiguous_count >= 2

    def _generate_question(
        self, task: str, available_skills: list[dict[str, Any]],
    ) -> tuple[str, list[str]]:
        """Generate a clarification question based on the ambiguous task."""
        task_lower = task.lower()

        if "deliver" in task_lower or "bring" in task_lower:
            return "Where should I deliver it?", ["room 1", "room 2", "room 3", "back to dock"]

        if "go" in task_lower or "move" in task_lower:
            return "Where should I go?", ["room 1", "room 2", "room 3", "charging station"]

        if "pick" in task_lower or "grab" in task_lower:
            return "What should I pick up?", ["the red box", "the blue box", "the nearest object"]

        # Generic question
        skill_names = [s.get("name", s["skill_id"]) for s in available_skills[:5]]
        return (
            f"I'm not sure what you want. Could you clarify? "
            f"I can: {', '.join(skill_names)}",
            skill_names,
        )

    def reset_context(self) -> None:
        """Clear the conversation context."""
        self._context.clear()

    @property
    def context(self) -> list[dict[str, str]]:
        return list(self._context)


# ---------------------------------------------------------------------------
# IN-09: Skill-constrained prompting
# ---------------------------------------------------------------------------

def build_constrained_prompt(
    available_skills: list[dict[str, Any]],
    capabilities: list[str],
    include_signatures: bool = True,
) -> str:
    """
    IN-09: Build a system prompt that injects real handler signatures.

    Instead of just listing skill names, includes parameter types, required
    capabilities, and usage examples so the LLM is constrained to valid plans.
    """
    lines = [
        "You are a robot task planner for APYROBO.",
        "",
        "Create a plan as a JSON array of steps.",
        "Each step: {\"skill_id\": \"<id>\", \"parameters\": {<params>}}",
        "",
        "## Available Skills",
        "",
    ]

    for skill in available_skills:
        sid = skill["skill_id"]
        desc = skill.get("description", "")
        cap = skill.get("required_capability", "custom")
        params = skill.get("parameters", {})

        lines.append(f"### `{sid}`")
        if desc:
            lines.append(f"  {desc}")
        lines.append(f"  Required capability: {cap}")

        if include_signatures and params:
            param_strs = []
            for pname, pval in params.items():
                ptype = type(pval).__name__ if pval is not None else "any"
                param_strs.append(f"    - {pname}: {ptype} = {pval!r}")
            lines.append("  Parameters:")
            lines.extend(param_strs)

        # Example usage
        example_params = {}
        if sid == "navigate_to":
            example_params = {"x": 1.0, "y": 2.0}
        elif sid == "rotate":
            example_params = {"angle_rad": 1.57}
        elif params:
            example_params = {k: v for k, v in params.items() if v is not None}

        if example_params:
            lines.append(f"  Example: {{\"skill_id\": \"{sid}\", \"parameters\": {json.dumps(example_params)}}}")
        lines.append("")

    lines.extend([
        "## Robot Capabilities",
        f"  {json.dumps(capabilities)}",
        "",
        "## Rules",
        "- Only use skills matching the robot's capabilities",
        "- Order matters: skills execute sequentially",
        "- navigate_to before pick/place if the robot must move first",
        "- Impossible tasks → return []",
        "",
        "Respond ONLY with a JSON array.",
    ])

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Provider registry
# ---------------------------------------------------------------------------

_PROVIDERS: dict[str, type[AgentProvider]] = {
    "rule": RuleBasedProvider,
    "llm": LLMProvider,
    "tool_calling": ToolCallingProvider,
    "multi_turn": MultiTurnProvider,
}


def get_provider(name: str, **kwargs: Any) -> AgentProvider:
    """Get a provider instance by name."""
    cls = _PROVIDERS.get(name)
    if cls is None:
        raise ValueError(f"Unknown provider: {name!r}. Available: {list(_PROVIDERS)}")
    return cls(**kwargs)


# ---------------------------------------------------------------------------
# Agent — the main entry point
# ---------------------------------------------------------------------------

class Agent:
    """
    AI-powered task planner and executor.

    IN-01: Passes urgency= through to the inference router.
    IN-06: Supports multi-turn planning with clarification.
    IN-09: Uses skill-constrained prompting for better plans.

    Usage:
        agent = Agent(provider="rule")             # no API key needed
        agent = Agent(provider="llm", model="gpt-6-luna")  # requires litellm
        agent = Agent(provider="routed", router=router) # edge/cloud routing

        # With urgency (IN-01):
        result = agent.execute(task="obstacle! reroute", robot=robot, urgency="high")

        # With a skill registry (SK-02 — idiomatic production usage):
        from apyrobo.skills.registry import SkillRegistry
        reg = SkillRegistry()
        agent = Agent(provider="rule", registry=reg)

        # With a skill library for custom skills:
        from apyrobo.skills.library import SkillLibrary
        lib = SkillLibrary("/workspace/skills")
        agent = Agent(provider="rule", library=lib)

        result = agent.execute(task="go to (3, 3)", robot=robot)

        # The rule planner needs coordinates; free-text tasks such as
        # "deliver package to room 3" need Agent(provider="llm").
    """

    def __init__(self, provider: str = "auto", **kwargs: Any) -> None:
        self._library = kwargs.pop("library", None)
        self._registry: SkillRegistry | None = kwargs.pop("registry", None)
        self._use_constrained_prompt = kwargs.pop("constrained_prompt", False)
        # Extra regex patterns for the rule-based provider.
        self._rule_patterns: list[tuple[str, str]] = kwargs.pop("patterns", [])

        # VC-02: Optional agent memory for episodic + semantic knowledge
        from apyrobo.memory import AgentMemory
        self.memory: AgentMemory | None = kwargs.pop("memory", None)

        # Live telemetry context — inject robot state into LLM prompts
        self._telemetry: Any = kwargs.pop("telemetry_provider", None)

        # Auto-discover default registry if none provided
        if self._registry is None and DEFAULT_REGISTRY_DIR.exists():
            try:
                self._registry = SkillRegistry()
                if self._registry.package_count > 0:
                    logger.info(
                        "Auto-discovered registry with %d packages",
                        self._registry.package_count,
                    )
                else:
                    self._registry = None
            except Exception:
                logger.debug("Could not load default registry, skipping")
                self._registry = None

        if provider == "routed":
            # Use the inference router
            router = kwargs.pop("router", None)
            if router is None:
                raise ValueError("provider='routed' requires a 'router' argument")
            self._provider = router
            logger.info("Agent using inference router")
        elif provider == "multi_turn":
            inner_name = kwargs.pop("inner_provider", "rule")
            inner = get_provider(inner_name, **kwargs)
            self._provider = MultiTurnProvider(inner_provider=inner)
            logger.info("Agent using multi-turn provider")
        elif provider == "rule":
            self._provider = RuleBasedProvider(patterns=self._rule_patterns)
            logger.info("Agent using rule-based provider")
        elif provider == "auto":
            # Try LLM first, fall back to rule-based
            try:
                import litellm  # noqa: F401
                self._provider = LLMProvider(**kwargs)
                logger.info("Agent using LLM provider")
            except ImportError:
                self._provider = RuleBasedProvider(patterns=self._rule_patterns)
                logger.info(
                    "Agent using rule-based provider (litellm not installed — "
                    "for LLM planning: pip install 'apyrobo[llm]')"
                )
                emit_event(
                    "agent.degraded",
                    reason="litellm_not_installed",
                    provider="RuleBasedProvider",
                )
        else:
            self._provider = get_provider(provider, **kwargs)

        # The provider that made the latest plan: self._provider, or the rule
        # planner when an LLM failed and plan() fell back to it.
        self.planned_by: AgentProvider = self._provider
        # Why the LLM failed when the latest plan fell back to the rule planner,
        # or None when it did not fall back.
        self.fallback_reason: str | None = None
        # The question a multi_turn provider asked when the latest plan fell
        # back to the rule planner because nobody could answer it, or None.
        self.unanswered_question: str | None = None
        # Why the latest rule-planner plan was refused, or None (see plan()).
        self.last_refusal: str | None = None
        # Set by plan_interactive() so the provider's question reaches its callback.
        self._pass_clarification = False

        self._last_events: list[ExecutionEvent] = []
        self._last_state: ExecutionState | None = None
        self._correction_learner: Any = None
        self._last_task: str = ""
        # Fallback reasons already logged as warnings: one agent plans a
        # task more than once (the CLI checks, then executes), and the same
        # "litellm is required" warning three times is noise.
        self._degraded_warned: set[str] = set()

    @property
    def provider(self) -> AgentProvider:
        """The provider this agent plans with."""
        return self._provider

    def _get_skill_catalog(self) -> dict[str, Skill]:
        """
        Get the merged skill catalog.

        Priority (highest wins): library > registry > built-in.
        """
        catalog = dict(BUILTIN_SKILLS)
        if self._registry is not None:
            catalog.update(self._registry.all_skills())
        if self._library is not None:
            catalog.update(self._library.all_skills())
        return catalog

    def plan(
        self, task: str, robot: Robot, urgency: str | None = None, *, check: bool = True
    ) -> SkillGraph:
        """
        Plan a task: turn natural language into a SkillGraph.

        A plan from the rule planner is held to the checks ``apyrobo mcp`` and
        ``apyrobo plan`` make: a task it cannot plan as asked (no readable
        target, or steps it would drop) gives an empty graph, and
        :attr:`last_refusal` says why. It never drives to a placeholder. A task
        matched by a pattern you registered yourself
        (``RuleBasedProvider(patterns=...)``) is planned as you mapped it.
        ``check=False`` returns the plan as the provider made it, unchecked
        (``apyrobo mcp`` runs these checks itself).

        Returns a SkillGraph ready for execution.
        """
        self.last_refusal = None

        def mapped(rule: RuleBasedProvider) -> bool:
            """Whether a pattern of the caller's own matches the task."""
            patterns = getattr(rule, "_extra_patterns", ())
            return any(re.search(p, task.lower()) for p, _ in patterns)

        text = task
        if check and isinstance(self._provider, RuleBasedProvider) and not mapped(self._provider):
            # As the MCP server sends it: "x=3 y=3" spelled (3, 3), and a
            # delivery with one place starting from where the robot is.
            text = self._toolbox(robot)._rule_planner_text(task)
        graph = self._plan_unchecked(text, robot, urgency=urgency)
        rule = self.planned_by
        if not check or not isinstance(rule, RuleBasedProvider):
            return graph
        if len(graph) and mapped(rule):
            return graph

        # The same checks the MCP server runs, on the plan already made.
        _, plan = self._toolbox(robot)._check_plan(task, text, graph)
        reason = plan.get("reason")
        if reason is None:
            return graph
        # The MCP wording names MCP tools; say it for the Python API.
        hint = fallback_hint(self)
        if hint:
            reason = reason.replace(MCP_OTHER_TASKS_HINT, hint)
        self.last_refusal = reason.replace(
            "use move_to and rotate directly, or start the server with --provider llm",
            'use Agent(provider="llm")',
        )
        logger.warning("Agent: task not planned: %s", self.last_refusal)
        return SkillGraph()

    def _note_router_fallback(self) -> None:
        """
        Record a plan the inference router made with its rule-based fallback.

        When every tier fails, :class:`InferenceRouter` plans with the rule
        planner itself. That plan used to skip the checks :meth:`plan` runs on
        a rule-planner plan, so a task the rule planner did not recognise
        ran its last-resort ``report_status`` step and came back completed.
        """
        from apyrobo.inference.router import InferenceRouter

        router = self._provider
        if not isinstance(router, InferenceRouter):
            return
        reason = router.fallback_reason
        if reason:
            self.planned_by = router._fallback
            self.fallback_reason = reason

    def _toolbox(self, robot: Robot) -> Any:
        """The MCP server's planning checks for *robot*, with no policy."""
        from apyrobo.mcp_server import RobotToolbox

        uri = getattr(robot, "robot_id", None) or "this robot"
        return RobotToolbox(robot, robot, self, uri)

    def _plan_unchecked(
        self, task: str, robot: Robot, urgency: str | None = None
    ) -> SkillGraph:
        """
        Plan a task as the provider returns it, without the rule-planner checks.

        IN-01: Passes urgency= to the router if using routed provider.
        IN-09: Uses constrained prompt if enabled.

        Returns a SkillGraph ready for execution.
        """
        caps = robot.capabilities()
        catalog = self._get_skill_catalog()

        # Build skill catalog for the planner
        available_skills = []
        for skill in catalog.values():
            available_skills.append({
                "skill_id": skill.skill_id,
                "name": skill.name,
                "description": skill.description,
                "required_capability": skill.required_capability.value,
                "parameters": skill.parameters,
            })

        capability_names = [c.capability_type.value for c in caps.capabilities]

        # VC-02: Inject memory context into LLM-based providers
        if self.memory and isinstance(self._provider, (LLMProvider, ToolCallingProvider)):
            memory_context = self.memory.to_context_string()
            if memory_context:
                task = f"{task}\n\n[Agent Memory Context]\n{memory_context}"

        # Live telemetry context — inject current robot state so LLM knows
        # position, battery, velocity, and sensor health without tool calls
        if self._telemetry is not None and isinstance(
            self._provider, (LLMProvider, ToolCallingProvider)
        ):
            try:
                telemetry_str = self._telemetry.get_context_string()
                if telemetry_str:
                    task = f"{task}\n\n{telemetry_str}"
            except Exception as _tel_exc:
                logger.debug("TelemetryContextProvider error: %s", _tel_exc)

        # IN-09: Optionally inject constrained prompt into provider
        if self._use_constrained_prompt and isinstance(self._provider, LLMProvider):
            self._provider.SYSTEM_PROMPT = build_constrained_prompt(
                available_skills, capability_names,
            )

        # Ask the provider to plan (IN-01: forward urgency)
        # Only a provider that takes urgency gets it; one that does not plans
        # without it. Checked up front, so a failure inside plan() always
        # reaches the rule-planner fallback below.
        plan_kwargs: dict[str, Any] = {}
        if urgency is not None and _takes_keyword(self._provider.plan, "urgency"):
            plan_kwargs["urgency"] = urgency

        self.planned_by = self._provider
        self.fallback_reason = None
        self.unanswered_question = None
        if isinstance(self._provider, MultiTurnProvider) and isinstance(
            self._provider._inner, RuleBasedProvider
        ):
            # A clear task goes to the inner rule planner, so it gets its checks.
            self.planned_by = self._provider._inner
        try:
            steps = self._provider.plan(task, available_skills, capability_names, **plan_kwargs)
            self._note_router_fallback()
        except Exception as exc:
            if isinstance(exc, ClarificationNeeded) and getattr(self, "_pass_clarification", False):
                # plan_interactive() asks its answer_callback; not a provider failure.
                raise
            # Degraded-mode fallback: LLM provider failed at runtime (network error,
            # rate limit, wrong API key, etc.) — fall back to rule-based so the robot
            # is never stranded waiting for an unavailable LLM.
            if not isinstance(self._provider, RuleBasedProvider):
                reason = str(exc)
                warned = getattr(self, "_degraded_warned", None)
                if warned is None:
                    warned = self._degraded_warned = set()
                log = logger.debug if reason in warned else logger.warning
                warned.add(reason)
                question = None
                if isinstance(exc, ClarificationNeeded):
                    # A question with nobody to ask (plan(), the CLI, the MCP
                    # server): no LLM failed, so do not say one did.
                    question = exc.question
                    log(
                        "Agent: the planner asked a question (%s) and nothing "
                        "here can answer it, so the rule planner plans instead",
                        question,
                    )
                else:
                    log(
                        "Agent: LLM provider failed (%s), "
                        "falling back to rule-based (degraded mode)",
                        exc,
                    )
                emit_event(
                    "agent.degraded",
                    reason=str(exc),
                    provider=type(self._provider).__name__,
                    task=task,
                )
                fallback = RuleBasedProvider(patterns=self._rule_patterns)
                self.planned_by = fallback
                if question is None:
                    self.fallback_reason = reason
                else:
                    self.unanswered_question = question
                try:
                    steps = fallback.plan(task, available_skills, capability_names)
                except Exception:
                    steps = []
            else:
                raise

        # Build the graph
        graph = SkillGraph()
        prev_id: str | None = None

        for step in steps:
            skill_id = step.get("skill_id", "")
            params = step.get("parameters", {})

            # Look up the skill in the full catalog
            if skill_id in catalog:
                skill = catalog[skill_id]
            else:
                logger.warning("Unknown skill %r in plan, creating custom", skill_id)
                skill = Skill(
                    skill_id=skill_id,
                    name=skill_id,
                    description=f"Custom skill: {skill_id}",
                )

            # Make skill IDs unique if the same skill appears multiple times
            unique_id = f"{skill_id}_{len(graph.skills)}"
            unique_skill = Skill(
                skill_id=unique_id,
                name=skill.name,
                description=skill.description,
                required_capability=skill.required_capability,
                preconditions=skill.preconditions,
                postconditions=skill.postconditions,
                parameters=skill.parameters,
                timeout_seconds=skill.timeout_seconds,
                retry_count=skill.retry_count,
            )

            depends_on = [prev_id] if prev_id else []
            graph.add_skill(unique_skill, depends_on=depends_on, parameters=params)
            prev_id = unique_id

        logger.info("Agent planned %d skills for task: %r", len(graph), task)
        return graph

    def execute(self, task: str, robot: Robot,
                on_event: Any = None, parallel: bool = False,
                urgency: str | None = None,
                state_store: Any = None,
                replanning: bool = True,
                max_replans: int = 2,
                verification: bool = False,
                verifier: Any = None,
                correction_learner: Any = None) -> TaskResult:
        """
        Plan and execute a task end-to-end.

        IN-01: urgency= is forwarded to the inference router.
        OB-03: Wraps entire execution in trace_context for correlation.
        RP-01: On skill failure, an LLM-backed agent may replan up to max_replans times.
        VF-01: When verification=True, the TaskVerifier checks each skill via VLM.
        CL-01: If correction_learner is set, augments the task with past corrections.

        Args:
            task: Natural language task description
            robot: Robot to execute on
            on_event: Optional callback for execution events
            parallel: If True, run independent skills concurrently
            urgency: Urgency level ("high", "normal", "low") for routing
            state_store: Optional StorageBackend for crash recovery (OB-02)
            replanning: If True (default), replan on failure when using LLMProvider.
            max_replans: Maximum replan attempts before giving up (default 2).
            correction_learner: Optional CorrectionLearner; augments task prompt with
                past corrections before planning.

        Returns:
            TaskResult with outcome summary
        """
        from apyrobo.skills.replanner import Replanner, ReplanContext

        # CL-01: Store correction_learner and last task for record_correction().
        if correction_learner is not None:
            self._correction_learner = correction_learner
        self._last_task = task

        # OB-03: Trace context propagation from Agent through all layers
        with trace_context(task=task, component="agent",
                           robot_id=getattr(robot, 'robot_id', "unknown"),
                           urgency=urgency or "normal") as ctx:
            trace_id = ctx.get("trace_id")

            # CL-01: Augment task with past corrections before planning.
            planning_task = task
            if correction_learner is not None:
                planning_task = correction_learner.augment_prompt(task, task)

            # Plan (IN-01: forward urgency)
            graph = self.plan(planning_task, robot, urgency=urgency)

            if len(graph) == 0:
                emit_event("task_failed", task=task, reason="no_plan", trace_id=trace_id)
                return TaskResult(
                    task_name=task,
                    status="failed",
                    error=self.last_refusal or "Agent could not create a plan for this task",
                )

            # RP-01: Only LLMProvider-backed agents can replan.
            _can_replan = replanning and isinstance(self._provider, LLMProvider)
            replan_count = 0
            result: TaskResult | None = None

            while True:
                # Execute with shared state
                state = ExecutionState()
                executor = SkillExecutor(robot, state=state, state_store=state_store)
                if on_event:
                    executor.on_event(on_event)

                # Also capture events internally
                self._last_events = []
                executor.on_event(lambda e: self._last_events.append(e))

                # VF-01: Per-step VLM verification if requested.
                if verification and verifier is not None:
                    result = self._execute_graph_verified(graph, executor, verifier, robot)
                else:
                    result = executor.execute_graph(graph, parallel=parallel, trace_id=trace_id)
                result.task_name = task
                self._last_state = state

                status_val = (
                    result.status.value
                    if hasattr(result.status, "value")
                    else str(result.status)
                )

                if status_val == "completed" or not _can_replan or replan_count >= max_replans:
                    break

                # RP-01: Build replan context from failure details.
                replan_count += 1
                m = re.search(r"Skill '([^']+)' failed", result.error or "")
                raw_failed = m.group(1) if m else "unknown"
                parts = raw_failed.rsplit("_", 1)
                failed_skill_id = (
                    parts[0] if len(parts) == 2 and parts[1].isdigit() else raw_failed
                )

                order = graph.get_execution_order()
                completed_steps = [
                    {
                        "skill_id": s.skill_id,
                        "parameters": graph.get_parameters(s.skill_id),
                    }
                    for s in order[: result.steps_completed]
                ]

                catalog = self._get_skill_catalog()
                available_skills = [
                    {
                        "skill_id": s.skill_id,
                        "name": s.name,
                        "description": s.description,
                        "required_capability": s.required_capability.value,
                        "parameters": s.parameters,
                    }
                    for s in catalog.values()
                ]
                caps = robot.capabilities()
                capability_names = [c.capability_type.value for c in caps.capabilities]

                context = ReplanContext(
                    task=task,
                    failed_skill_id=failed_skill_id,
                    completed_steps=completed_steps,
                    replan_attempt=replan_count,
                    available_skills=available_skills,
                    capabilities=capability_names,
                    error=result.error or "",
                )

                replanner = Replanner(self._provider)
                try:
                    new_steps = replanner.replan(context)
                except Exception as exc:
                    logger.warning("Replanner failed (attempt %d): %s", replan_count, exc)
                    break

                emit_event(
                    "task.replanned",
                    task=task,
                    failed_step=failed_skill_id,
                    replan_attempt=replan_count,
                    new_plan_length=len(new_steps),
                    trace_id=trace_id,
                )

                new_graph = self._steps_to_graph(new_steps, catalog)
                if len(new_graph) == 0:
                    logger.warning("Replanner returned empty plan, giving up")
                    break
                graph = new_graph

            assert result is not None  # loop always executes at least once

            # VC-02: Record episode in memory after execution
            if self.memory is not None:
                plan_steps = [
                    {"skill_id": s.skill_id, "parameters": graph.get_parameters(s.skill_id)}
                    for s in graph.get_execution_order()
                ]
                self.memory.record_episode(
                    task=task,
                    plan=plan_steps,
                    result={
                        "status": result.status.value if hasattr(result.status, "value") else str(result.status),
                        "steps_completed": result.steps_completed,
                        "steps_total": result.steps_total,
                        "error": result.error,
                    },
                )

            return result

    # ------------------------------------------------------------------
    # VF-01: VLM skill verification
    # ------------------------------------------------------------------

    def _execute_graph_verified(
        self,
        graph: SkillGraph,
        executor: SkillExecutor,
        verifier: Any,
        robot: Any,
    ) -> TaskResult:
        """Execute graph step-by-step, calling verifier after each skill."""
        order = graph.get_execution_order()
        completed = 0

        for skill in order:
            params = graph.get_parameters(skill.skill_id)
            status = executor.execute_skill(skill, params)

            if status == SkillStatus.FAILED:
                return TaskResult(
                    task_name=f"graph_{len(order)}_skills",
                    status=TaskStatus.FAILED,
                    steps_completed=completed,
                    steps_total=len(order),
                    error=f"Skill {skill.skill_id!r} failed",
                    recovery_actions_taken=[RecoveryAction.ABORT],
                )

            vr = verifier.verify_skill(skill.skill_id, robot=robot)
            if not vr.verified:
                if vr.confidence > 0.5:
                    emit_event(
                        "skill.verification_failed",
                        skill_id=skill.skill_id,
                        confidence=vr.confidence,
                        observation=vr.observation,
                        suggested_action=vr.suggested_action,
                    )
                    return TaskResult(
                        task_name=f"graph_{len(order)}_skills",
                        status=TaskStatus.FAILED,
                        steps_completed=completed,
                        steps_total=len(order),
                        error=(
                            f"Skill {skill.skill_id!r} failed verification: "
                            f"{vr.observation}"
                        ),
                        recovery_actions_taken=[RecoveryAction.ABORT],
                    )
                else:
                    logger.warning(
                        "Verification uncertain for %r (confidence=%.2f): %s",
                        skill.skill_id, vr.confidence, vr.observation,
                    )
                    emit_event(
                        "skill.verification_uncertain",
                        skill_id=skill.skill_id,
                        confidence=vr.confidence,
                        observation=vr.observation,
                    )

            completed += 1

        return TaskResult(
            task_name=f"graph_{len(order)}_skills",
            status=TaskStatus.COMPLETED,
            confidence=1.0,
            steps_completed=completed,
            steps_total=len(order),
        )

    # ------------------------------------------------------------------
    # IN-06: Multi-turn planning support
    # ------------------------------------------------------------------

    def plan_interactive(self, task: str, robot: Robot,
                         answer_callback: Any = None,
                         urgency: str | None = None) -> SkillGraph:
        """
        IN-06: Plan with multi-turn clarification.

        If the provider raises ClarificationNeeded, calls answer_callback
        to get the user's answer, then retries with the clarified task.

        Args:
            task: Natural language task description
            robot: Robot to plan for
            answer_callback: Function(question, options) -> answer string
            urgency: Urgency level for routing

        Returns:
            SkillGraph after clarification (if needed)
        """
        if answer_callback is None:
            # Nobody to ask: plan as plan() does (a question from the provider
            # falls back to the rule planner, with its checks).
            return self.plan(task, robot, urgency=urgency)
        self._pass_clarification = True
        try:
            return self.plan(task, robot, urgency=urgency)
        except ClarificationNeeded as e:
            question, options = e.question, e.options
        finally:
            self._pass_clarification = False
        # Get answer from user; a second question falls back as plan() does.
        answer = answer_callback(question, options)
        augmented_task = f"{task} ({answer})"
        return self.plan(augmented_task, robot, urgency=urgency)

    def _steps_to_graph(self, steps: list[dict[str, Any]],
                        catalog: dict[str, Skill]) -> SkillGraph:
        """Convert plan steps to a SkillGraph."""
        graph = SkillGraph()
        prev_id: str | None = None
        for step in steps:
            skill_id = step.get("skill_id", "")
            params = step.get("parameters", {})
            if skill_id in catalog:
                skill = catalog[skill_id]
            else:
                skill = Skill(skill_id=skill_id, name=skill_id, description=f"Custom: {skill_id}")
            unique_id = f"{skill_id}_{len(graph.skills)}"
            unique_skill = Skill(
                skill_id=unique_id, name=skill.name, description=skill.description,
                required_capability=skill.required_capability,
                preconditions=skill.preconditions, postconditions=skill.postconditions,
                parameters=skill.parameters, timeout_seconds=skill.timeout_seconds,
                retry_count=skill.retry_count,
            )
            depends_on = [prev_id] if prev_id else []
            graph.add_skill(unique_skill, depends_on=depends_on, parameters=params)
            prev_id = unique_id
        return graph

    # ------------------------------------------------------------------
    # CL-01: Correction learning
    # ------------------------------------------------------------------

    def record_correction(
        self,
        original_step: dict[str, Any],
        corrected_step: dict[str, Any],
        reason: str = "",
    ) -> Any:
        """Convenience wrapper — record a correction for the most recent task.

        Delegates to the CorrectionLearner passed to the last ``execute()``
        call.  Returns the new Correction, or None if no learner is attached.
        """
        if self._correction_learner is None:
            logger.warning("record_correction called but no CorrectionLearner is attached")
            return None
        return self._correction_learner.record_correction(
            self._last_task, original_step, corrected_step, reason
        )

    # ------------------------------------------------------------------
    # IN-03: Streaming plan support
    # ------------------------------------------------------------------

    def stream_plan(self, task: str, robot: Robot,
                    urgency: str | None = None) -> Generator[dict[str, Any], None, None]:
        """
        IN-03: Yield skill steps as they become available.

        Only works with routed provider (InferenceRouter) or LLMProvider.
        """
        caps = robot.capabilities()
        catalog = self._get_skill_catalog()

        available_skills = [
            {
                "skill_id": s.skill_id, "name": s.name,
                "description": s.description,
                "required_capability": s.required_capability.value,
                "parameters": s.parameters,
            }
            for s in catalog.values()
        ]
        capability_names = [c.capability_type.value for c in caps.capabilities]

        kwargs: dict[str, Any] = {}
        stream = getattr(self._provider, "stream_plan", None)
        if urgency and stream is not None and _takes_keyword(stream, "urgency"):
            kwargs["urgency"] = urgency

        if stream is not None:
            yield from self._provider.stream_plan(
                task, available_skills, capability_names, **kwargs
            )
        else:
            # Fallback: batch plan then yield
            steps = self._provider.plan(task, available_skills, capability_names)
            yield from steps

    @property
    def last_events(self) -> list[ExecutionEvent]:
        """Events from the most recent execution."""
        return list(self._last_events)

    @property
    def last_state(self) -> ExecutionState | None:
        """Execution state from the most recent execution."""
        return self._last_state
