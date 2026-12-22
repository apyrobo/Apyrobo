"""docker/.env.example is the first file docs/deployment.md has people copy.

It used to say APYROBO_REDIS_URL gave "shared state persistence" and that
leaving it empty fell back to "in-process SQLite". apyrobo.api.app reads only
APYROBO_API_KEY and keeps tasks in process memory, so neither was true.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_EXAMPLE = ROOT / "docker" / ".env.example"
COMPOSE = ROOT / "docker" / "docker-compose.yml"
SECRET = ROOT / "k8s" / "secret.yaml"


def _gateway_source() -> str:
    return "".join(p.read_text() for p in (ROOT / "apyrobo" / "api").glob("*.py"))


def _variables_with_comments() -> list[tuple[str, str]]:
    """(name, the comment lines right above it) for each variable in the file."""
    out: list[tuple[str, str]] = []
    comment: list[str] = []
    for line in ENV_EXAMPLE.read_text().splitlines():
        if line.startswith("#"):
            comment.append(line)
        elif m := re.match(r"([A-Z_]+)=", line):
            out.append((m.group(1), "\n".join(comment)))
            comment = []
        else:
            comment = []
    return out


def test_every_variable_the_gateway_ignores_says_so():
    source = _gateway_source()
    variables = _variables_with_comments()
    assert variables, "no variables in docker/.env.example"
    for name, comment in variables:
        if f'"{name}"' in source:
            continue
        assert "Not read by the gateway yet" in comment, (
            f"docker/.env.example sets {name} without saying the gateway ignores it"
        )


def test_the_api_key_is_read():
    assert '"APYROBO_API_KEY"' in _gateway_source()
    assert "APYROBO_API_KEY" in dict(_variables_with_comments())


def test_no_file_promises_persistence_the_gateway_lacks():
    for path in (ENV_EXAMPLE, COMPOSE, SECRET):
        text = path.read_text().lower()
        assert "state persistence" not in text, path
        assert "in-process sqlite" not in text, path
        assert "optional redis password" not in text, path
