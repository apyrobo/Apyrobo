"""The models apyrobo picks when nobody names one.

Vendors switch models off, so each name stands here once. A model that a user
sets, in code, with ``--model`` or in apyrobo.yaml, is passed on unchanged.
"""

# Where to look for retirement dates:
# https://claude.com/changelog
# https://developers.openai.com/api/docs/deprecations
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5-5"
DEFAULT_OPENAI_MODEL = "gpt-6-luna"

# Reasoning models spend part of this before they write the answer.
DEFAULT_MAX_TOKENS = 4096
