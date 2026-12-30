"""The models apyrobo picks when nobody names one.

Vendors switch models off, so each name stands here once. A model that a user
sets with ``--model`` or ``Agent(model=...)`` is passed on unchanged.
``agent.model`` in apyrobo.yaml is read only by scripts/preflight.py today;
plan, execute and mcp do not read it.
"""

import logging
import os
from typing import Any

# Where to look for retirement dates:
# https://claude.com/changelog
# https://developers.openai.com/api/docs/deprecations
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5-5"
DEFAULT_OPENAI_MODEL = "gpt-6-luna"

# The compute profiles in apyrobo/profiles/schema.py.
DEFAULT_ANTHROPIC_FAST_MODEL = "claude-haiku-4-5-20251001"  # base and cpu-only
WORKSTATION_GPU_PROFILE_MODEL = "claude-sonnet-4-6"
CLOUD_PROFILE_MODEL = "claude-opus-4-7"

# Reasoning models spend part of this before they write the answer.
DEFAULT_MAX_TOKENS = 4096

#: Short ``--provider`` names: the planner each stands for and its model.
PROVIDER_ALIASES: dict[str, tuple[str, str]] = {
    "anthropic": ("llm", DEFAULT_ANTHROPIC_MODEL),
    "claude": ("llm", DEFAULT_ANTHROPIC_MODEL),
    "openai": ("llm", DEFAULT_OPENAI_MODEL),
    "gpt": ("llm", DEFAULT_OPENAI_MODEL),
    "gpt4": ("llm", DEFAULT_OPENAI_MODEL),
    "gpt-4": ("llm", DEFAULT_OPENAI_MODEL),
    "ollama": ("llm", "ollama/llama3"),
}


def resolve_provider(provider: str, model: str | None = None) -> tuple[str, str | None]:
    """``(planner, model)`` for a ``--provider`` name such as ``claude``.

    An alias gives its planner and default model; a ``model`` that is given
    wins over that default. Any other name comes back unchanged.
    """
    alias = PROVIDER_ALIASES.get(provider.lower())
    if alias:
        planner, default_model = alias
        return planner, model or default_model
    return provider, model


def model_not_found(exc: BaseException, model: str) -> str | None:
    """The message for a provider that says ``model`` does not exist, else None.

    Providers answer a retired or misspelled model name with a 404
    (litellm's ``NotFoundError``), whose text is the provider's own JSON. The
    first line returned names the model, says why it may be missing and how to
    pick another; the provider's text follows on the next line, for the log.
    """
    text = str(exc)
    lowered = text.lower()
    if not (
        type(exc).__name__ == "NotFoundError"
        or getattr(exc, "status_code", None) == 404
        or "model_not_found" in lowered
        or ("not_found_error" in lowered and "model" in lowered)
    ):
        return None
    first = (
        f"model {model} was not found by its provider: it may be retired or "
        "misspelled; choose another with --model (apyrobo plan, execute "
        "and mcp) or Agent(model=...)"
    )
    return f"{first}\n{text}" if text else first


def quiet_litellm(litellm: Any) -> Any:
    """Hide litellm's own help banner on a failed call; return the module.

    On every failed call litellm prints "Give Feedback / Get Help" and a
    "LiteLLM.Info" line, so a wrong key showed that banner once per attempt
    before APYROBO's one-line warning. APYROBO's warning already names the
    error. The banner stays when apyrobo logs at DEBUG (``apyrobo -v``) or
    when LITELLM_LOG is set, the two ways people ask litellm for detail.
    """
    if os.environ.get("LITELLM_LOG") or logging.getLogger("apyrobo").isEnabledFor(
        logging.DEBUG
    ):
        return litellm
    litellm.suppress_debug_info = True
    return litellm
