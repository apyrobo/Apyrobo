"""apyrobo.llm_models must not claim that apyrobo.yaml sets the model.

plan, execute and mcp take the model from --model or Agent(model=...);
agent.model in apyrobo.yaml is read only by scripts/preflight.py today.
"""

from pathlib import Path

import apyrobo.llm_models as llm_models

ROOT = Path(__file__).resolve().parent.parent


def test_docstring_does_not_say_apyrobo_yaml_sets_the_model():
    doc = " ".join((llm_models.__doc__ or "").split())
    assert "or in apyrobo.yaml" not in doc
    assert "--model" in doc
    assert "Agent(model=...)" in doc


def test_docstring_says_who_reads_agent_model():
    doc = " ".join((llm_models.__doc__ or "").split())
    assert "scripts/preflight.py" in doc
    assert "plan, execute and mcp do not read it" in doc


def test_only_preflight_reads_agent_model():
    """If plan, execute or mcp start reading agent.model, update the docstring."""
    readers = []
    for path in list((ROOT / "apyrobo").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py")):
        if path.name == "config.py" and path.parent.name == "apyrobo":
            continue
        if ".agent_model" in path.read_text(encoding="utf-8"):
            readers.append(path.relative_to(ROOT).as_posix())
    assert readers == ["scripts/preflight.py"]
