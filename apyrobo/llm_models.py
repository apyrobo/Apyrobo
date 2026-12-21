"""The models apyrobo picks when nobody names one.

Vendors switch models off, so each name stands here once. A model that a user
sets, in code, with ``--model`` or in apyrobo.yaml, is passed on unchanged.
"""

import logging
import os
from typing import Any

# Where to look for retirement dates:
# https://claude.com/changelog
# https://developers.openai.com/api/docs/deprecations
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5-5"
DEFAULT_OPENAI_MODEL = "gpt-6-luna"

# Reasoning models spend part of this before they write the answer.
DEFAULT_MAX_TOKENS = 4096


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
