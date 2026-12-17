"""Read the places a policy file names in a task for the rule planner.

The rule planner drives to coordinates only. :func:`resolve_places` writes each
named place as its coordinates ("go to the kitchen" becomes "go to (4.0, 1.5)"),
so the task then goes through every check a task with coordinates goes through.
Only a whole name counts, right after "to", "at" or "from", and a task it can
read only in part is refused: the robot never drives to a near miss.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

# How many names a refusal spells out.
_NAMES_SHOWN = 20

_PAIR = r"\(-?\d+\.\d+, -?\d+\.\d+\)"
# What may stand after a name. Anything else may make it another place:
# "kitchen table", "dock 3.5", "dock 3 and 4", "dock 3, 4".
_AFTER_NAME = (
    r"(?=\s*$|\s*[.;!?](?:\s|$)|\s*,\s*(?!\d)[a-z]"
    r"|\s+(?:and|then)\s+(?!\d)"
    r"|\s+(?:to|at|from|please|now|slowly|carefully|safely|gently|immediately)\b)"
)
# "next to the kitchen" is not the kitchen.
_NEAR = re.compile(
    r"\b(?:next|near|nearer|close|closer|adjacent|opposite|half-?\s?way|way)\s+$",
    re.IGNORECASE,
)
# A place after "to", "at" or "from" that is neither coordinates nor "here".
_UNREAD_PLACE = re.compile(
    r"\b(?:to|at|from)\b(?!\s*(?:\(|-?\d+(?:\.\d+)?\s*,\s*-?\d|here\b))", re.IGNORECASE
)
_SPEED_LEAD = re.compile(r"\bat\s+(?:a\s+)?(?=speed\b)", re.IGNORECASE)
# The two ends of a delivery, pick-up first, with nothing dropped in between.
_ANY_PAIR = r"\(?\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\)?"
_BOTH_ENDS = re.compile(
    rf"\b(?:from|at)\s+{_ANY_PAIR}\s*,?\s*(?:(?:and|then)\s+)*"
    r"(?:to|(?:deliver|bring|carry|transport|take|drop)\s+(?:(?:it|them|the\s+\w+)\s+)?"
    rf"(?:off\s+)?(?:to|at))\s+{_ANY_PAIR}",
    re.IGNORECASE,
)


def place_key(name: str) -> str:
    """How two place names compare: case, extra spaces and a leading "the" don't count."""
    words = name.casefold().split()
    if len(words) > 1 and words[0] == "the":
        words = words[1:]
    return " ".join(words)


@dataclass
class NamedTask:
    """A task with its place names written as coordinates."""

    text: str
    used: dict[str, tuple[float, float]] = field(default_factory=dict)
    #: True when the task uses a name in a way that was read only in part, so
    #: the robot must not move.
    unclear: bool = False


def known_places_text(places: Mapping[str, tuple[float, float]]) -> str:
    """The names a task may use, for a refusal."""
    names = list(places)
    shown = ", ".join(names[:_NAMES_SHOWN])
    if len(names) > _NAMES_SHOWN:
        shown += f" and {len(names) - _NAMES_SHOWN} more in robot_status"
    return f"The places it knows by name: {shown}."


def _name_pattern(name: str) -> str:
    return r"\s+".join(re.escape(word) for word in place_key(name).split())


def resolve_places(task: str, places: Mapping[str, tuple[float, float]]) -> NamedTask:
    """Write the named places in *task* as coordinates."""
    from apyrobo.skills.agent import RuleBasedProvider

    # A name with no letter ("3 4") would read as a coordinate. Longest first,
    # so "dock 3 north" is never taken for "dock 3".
    names = sorted(
        (n for n in places if any(c.isalpha() for c in n)),
        key=lambda n: len(place_key(n)), reverse=True,
    )
    if not names:
        return NamedTask(task)
    by_key = {place_key(n): n for n in names}
    any_name = "|".join(_name_pattern(n) for n in names)
    used: dict[str, tuple[float, float]] = {}

    def write(found: re.Match[str]) -> str:
        name = by_key.get(place_key(found[2]))
        if name is None or _NEAR.search(task[: found.start()]):
            return found[0]
        x, y = used[name] = places[name]
        return f"{found[1]} ({x:.6f}, {y:.6f})"

    text = re.sub(
        rf"\b(to|at|from)\s+(?:the\s+)?({any_name}){_AFTER_NAME}", write, task,
        flags=re.IGNORECASE,
    )
    if not used:
        # With a "dock 3" on the map, "dock 3, 4" may be two docks or (3, 4).
        clash = re.search(
            rf"\b(?:to|at|from)\s+(?:the\s+)?(?:{any_name})(?<=\d)\s*,\s*-?\d", task,
            flags=re.IGNORECASE,
        ) is not None
        # "the kitchen (4, 1.5)" is fine, "the kitchen (9, 9)" contradicts the map.
        for found in re.finditer(
            rf"(?<!\w)({any_name})\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", task,
            flags=re.IGNORECASE,
        ):
            spot = places.get(by_key.get(place_key(found[1]), ""))
            clash = clash or spot != (float(found[2]), float(found[3]))
        return NamedTask(task, unclear=clash)
    rest = RuleBasedProvider._SPEED.sub(" ", _SPEED_LEAD.sub(" ", text.lower()))
    pairs = len(re.findall(_ANY_PAIR, rest))
    unclear = (
        _UNREAD_PLACE.search(rest) is not None
        # A name it knows, left where it would be dropped without a word.
        or re.search(rf"(?<!\w)(?:{any_name})(?!\w)", re.sub(_PAIR, " ", rest)) is not None
        or (
            pairs == 2
            and any(word in rest for word in RuleBasedProvider.TASK_PATTERNS[0][0])
            and _BOTH_ENDS.search(rest) is None
        )
    )
    return NamedTask(text, used, unclear)
