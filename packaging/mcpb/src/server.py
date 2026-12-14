"""Entry point of the APYROBO Claude Desktop bundle (.mcpb).

Claude Desktop passes the bundle's settings as environment variables (see
manifest.json, server.mcp_config.env). This script turns them into
``apyrobo mcp`` flags and runs the server on stdio. Booleans arrive as the
strings "true"/"false"; empty settings, and settings the host left as an
unreplaced ``${user_config.…}`` placeholder, are dropped.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping

DEFAULT_ROBOT = "mock://turtlebot4"


def _setting(env: Mapping[str, str], name: str) -> str:
    value = (env.get(name) or "").strip()
    if value.startswith("${user_config."):
        return ""
    return value


def build_argv(env: Mapping[str, str]) -> list[str]:
    """Map the bundle's settings to the ``apyrobo mcp`` command line."""
    argv = ["mcp", "--robot", _setting(env, "APYROBO_ROBOT") or DEFAULT_ROBOT]

    policy_file = _setting(env, "APYROBO_POLICY_FILE")
    if policy_file:
        argv += ["--policy-file", policy_file]

    max_speed = _setting(env, "APYROBO_MAX_SPEED")
    if max_speed:
        argv += ["--max-speed", max_speed]

    for zone in _setting(env, "APYROBO_NO_GO").split(";"):
        zone = zone.strip().replace(" ", "")
        if zone:
            argv += ["--no-go", zone]

    if _setting(env, "APYROBO_CONFIRM_MOVES").lower() == "true":
        argv.append("--confirm-moves")

    if _setting(env, "APYROBO_CHECK_ZONES_DURING_MOVE").lower() == "true":
        argv.append("--check-zones-during-move")

    audit_log = _setting(env, "APYROBO_AUDIT_LOG")
    if audit_log:
        argv += ["--audit-log", audit_log]

    return argv


def main() -> None:
    from apyrobo.cli import main as apyrobo_main

    sys.argv = ["apyrobo", *build_argv(os.environ)]
    apyrobo_main()


if __name__ == "__main__":
    main()
