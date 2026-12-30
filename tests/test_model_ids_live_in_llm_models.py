"""Every Claude or GPT model id the package uses is spelled once, in llm_models.py.

When a vendor retires a model, one line changes. Docstrings and comments may
still name a model as an example.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from apyrobo.llm_models import (
    CLOUD_PROFILE_MODEL,
    DEFAULT_ANTHROPIC_FAST_MODEL,
    WORKSTATION_GPU_PROFILE_MODEL,
)
from apyrobo.profiles.schema import ComputeProfile, get_profile

PACKAGE = Path(__file__).resolve().parent.parent / "apyrobo"
# claude-desktop and claude-code are client names, not models; gpt-transcribe,
# the speech-to-text model, is named in --help text and is not a planner model.
MODEL_ID = re.compile(r"\bclaude-(?:haiku|sonnet|opus|instant|\d)[\w.-]*|\bgpt-\d[\w.-]*")


def _docstrings(tree: ast.AST) -> set[int]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                found.add(id(body[0].value))
    return found


def _model_ids_in_code(source: str, name: str) -> list[str]:
    tree = ast.parse(source)
    skip = _docstrings(tree)
    return [
        f"{name}:{node.lineno}: {match}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip
        for match in MODEL_ID.findall(node.value)
    ]


def test_no_model_id_outside_llm_models():
    files = [p for p in PACKAGE.rglob("*.py") if p.name != "llm_models.py"]
    assert len(files) > 50
    found = [
        hit
        for path in files
        for hit in _model_ids_in_code(
            path.read_text(encoding="utf-8"), str(path.relative_to(PACKAGE.parent))
        )
    ]
    assert found == []


@pytest.mark.parametrize(
    "text", ['"claude-haiku-4-5-20251001"', '"claude-sonnet-4-6"', '"gpt-6-luna"', '"gpt-4.1"']
)
def test_the_check_finds_a_model_id(text):
    assert _model_ids_in_code(f'"""Doc."""\nMODEL = {text}\n', "probe.py")


def test_the_check_skips_docstrings_and_comments():
    source = '"""Uses claude-sonnet-4-6."""\n# gpt-6-luna\ndef f():\n    """claude-opus-4-7"""\n'
    assert _model_ids_in_code(source, "probe.py") == []


@pytest.mark.parametrize("text", ["claude-desktop", "claude-code", "gpt-transcribe"])
def test_the_check_leaves_other_names_alone(text):
    assert not MODEL_ID.search(text)


def test_profiles_use_the_named_models():
    assert ComputeProfile(name="x").llm_model == DEFAULT_ANTHROPIC_FAST_MODEL
    assert get_profile("cpu-only").llm_model == DEFAULT_ANTHROPIC_FAST_MODEL
    assert get_profile("workstation-gpu").llm_model == WORKSTATION_GPU_PROFILE_MODEL
    assert get_profile("cloud").llm_model == CLOUD_PROFILE_MODEL
    assert DEFAULT_ANTHROPIC_FAST_MODEL == "claude-haiku-4-5-20251001"
