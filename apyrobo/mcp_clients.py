"""Ready-to-paste MCP client configs for ``apyrobo mcp``.

``apyrobo mcp config <client>`` prints the snippet a client needs to start
``apyrobo mcp``, with the executable resolved to an absolute path on this
machine (GUI clients such as Claude Desktop, Cursor and VS Code do not read your
shell's PATH) and the config file location for this operating system. For
Claude Code and the OpenAI Codex CLI it prints the ``mcp add`` command
instead, and the client writes its own config. For the Gemini CLI it prints the
``settings.json`` entry, with the ``gemini mcp add`` line as the alternative.
For the Antigravity CLI it prints the ``mcp_config.json`` entry (its docs name
no add command). For Cline it prints the ``cline_mcp_settings.json`` entry, with
an empty ``autoApprove`` list, and the ``cline mcp add`` line as the
alternative. For Windsurf's Cascade agent it prints the ``mcp_config.json``
entry. For Zed it prints the ``context_servers`` entry for Zed's
settings file.

With ``--ssh user@host`` the client on your laptop starts ``apyrobo mcp`` on
the robot over ssh instead, so MCP's stdio transport needs no new port or
transport. The server, and so the safety policy, runs on the robot.

It only prints. It never reads or writes the user's config files.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import yaml

from apyrobo.__version__ import __version__

#: Source used with ``uvx --from`` for versions PyPI has no ``apyrobo mcp`` in.
GIT_SOURCE = "git+https://github.com/apyrobo/Apyrobo"
#: First release that ships ``apyrobo mcp`` on PyPI.
FIRST_PYPI_MCP_RELEASE = (4, 2, 0)
#: ``--provider`` values that plan through litellm, which only ``apyrobo[llm]``
#: installs; ``apyrobo mcp`` refuses to start with one of them without it.
LLM_PROVIDERS = ("llm", "tool_calling")
#: Robot schemes whose adapter needs a package only an extra installs:
#: ``{scheme: (extra, package, module)}``. The server cannot start without it.
ROBOT_EXTRAS = {
    "mujoco": ("mujoco", "mujoco", "mujoco"),
    "vda5050": ("vda5050", "paho-mqtt", "paho"),
}

CLIENTS = ("claude-desktop", "cursor", "claude-code", "vscode", "codex", "gemini", "antigravity",
           "cline", "windsurf", "zed", "lmstudio", "goose")
#: Clients whose docs say they do not support MCP elicitation, which
#: ``--confirm-moves`` needs: with it every motion command would be refused.
NO_ELICITATION = {
    "zed": ("Zed does not support MCP elicitation, so with --confirm-moves every "
            "move would be refused; Zed already asks before each tool call by "
            "default (agent.tool_permissions.default \"confirm\"). Leave "
            "--confirm-moves out"),
}
#: Clients set up with a ``<cli> mcp add <name> -- <command>`` shell line.
ADD_COMMANDS = {"claude-code": "claude", "codex": "codex"}
LAUNCHERS = ("auto", "uvx", "apyrobo")

#: ssh options for an unattended stdio pipe. BatchMode makes a missing key fail
#: at once: over stdio there is nobody to answer a password prompt.
SSH_OPTIONS = (
    "-T",
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=10",
    "-o", "ServerAliveInterval=5",
    "-o", "ServerAliveCountMax=3",
)

_SSH_TARGET = re.compile(r"[A-Za-z0-9_.\[\]:%-]+(@[A-Za-z0-9_.\[\]:%-]+)?(?<![:@])\Z")
_HOST_WITH_PORT = re.compile(r"(.*@)?[^:]+:\d+\Z")

Which = Callable[[str], str | None]


def _own_script(name: str = "apyrobo") -> str | None:
    """The ``name`` script installed beside the Python running this process.

    That is the install the user just ran (a venv, a conda env, the system
    Python), whether or not its bin directory is on ``PATH``, so the config
    starts the same version that checked the flags.
    """
    exe = name + (".exe" if sys.platform == "win32" else "")
    for folder in (sysconfig.get_path("scripts"), str(Path(sys.executable).parent)):
        if folder:
            script = Path(folder) / exe
            if script.is_file() and os.access(script, os.X_OK):
                return str(script)
    return None


def find_executable(name: str) -> str | None:
    """``shutil.which``, except ``apyrobo`` is the running install's script first."""
    if name == "apyrobo":
        own = _own_script(name)
        if own:
            return own
    return shutil.which(name)


@dataclass(frozen=True)
class Launch:
    """How the client should start the server."""

    command: str
    args: list[str]
    note: str | None = None


def server_args(
    robot: str | None = None,
    policy: str | None = None,
    policy_file: str | None = None,
    max_speed: float | None = None,
    no_go: Sequence[str] | None = None,
    confirm_moves: bool = False,
    remote: bool = False,
    allow_area: Sequence[str] | None = None,
    audit_log: str | None = None,
    provider: str | None = None,
    max_move_seconds: float | None = None,
    check_zones_during_move: bool = False,
    watchdog_interval: float | None = None,
    model: str | None = None,
) -> list[str]:
    """The ``apyrobo mcp`` flags to pass through, in a stable order.

    ``policy_file`` and ``audit_log`` are made absolute because a GUI client
    starts the server from its own working directory, not yours. With
    ``remote`` the server runs on another machine, so the paths are the
    robot's: they cannot be checked here and must already be absolute.
    """
    from apyrobo.mcp_server import load_policy_file, parse_zone

    # An empty value (often an unset shell variable, --policy-file "$POLICY")
    # used to be dropped, so the config ran without the file, log or robot
    # that was asked for, and said nothing.
    _refuse_blank("--robot", robot, "a robot URI such as ros2://turtlebot4")
    _refuse_blank("--policy-file", policy_file, "the path of a JSON or YAML policy file")
    _refuse_blank("--audit-log", audit_log, "the path of the file to append to")
    _refuse_blank("--provider", provider, "a planner name such as rule")
    _refuse_blank("--model", model, "a LiteLLM model name")

    out: list[str] = []
    if robot:
        _check_robot(robot, remote)
        out += ["--robot", robot]
    if policy:
        out += ["--policy", policy]
    if policy_file and remote:
        out += ["--policy-file", _remote_path(policy_file, "--policy-file")]
    elif policy_file:
        path = Path(policy_file).expanduser().resolve()
        if not path.exists():
            raise ValueError(f"policy file not found: {policy_file}")
        # A folder or an unreadable file gets the server's own "cannot read"
        # line, which names the cause, rather than "not found".
        load_policy_file(path)  # the server reads it the same way at start
        out += ["--policy-file", str(path)]
    if max_speed is not None:
        # NaN and inf pass a plain "> 0" test, and the server refuses both.
        if not math.isfinite(max_speed) or max_speed <= 0:
            raise ValueError(f"--max-speed must be positive, got {max_speed}")
        out += ["--max-speed", f"{max_speed:g}"]
    for zone in no_go or []:
        parse_zone(zone)  # fail now, not when the client starts the server
        out += ["--no-go", zone.replace(" ", "")]
    for area in allow_area or []:
        parse_zone(area, "allowed area")
        out += ["--allow-area", area.replace(" ", "")]
    if confirm_moves:
        out.append("--confirm-moves")
    if audit_log and remote:
        out += ["--audit-log", _remote_path(audit_log, "--audit-log")]
    elif audit_log:
        path = Path(audit_log).expanduser().resolve()
        if path.is_dir() or not path.parent.is_dir():
            raise ValueError(f"cannot write an audit log at {audit_log}: "
                             "give a file in a folder that exists")
        out += ["--audit-log", str(path)]
    if max_move_seconds is not None:
        # Same check as the server's at start: NaN, inf, 0 and negatives are refused.
        if not math.isfinite(max_move_seconds) or max_move_seconds <= 0:
            raise ValueError(f"--max-move-seconds must be positive, got {max_move_seconds}")
        out += ["--max-move-seconds", _number(max_move_seconds)]
    if check_zones_during_move:
        out.append("--check-zones-during-move")
    if watchdog_interval is not None:
        from apyrobo.mcp_server import watchdog_interval_seconds

        # Same check as the server's at start: 0.2 to 10 seconds.
        out += ["--watchdog-interval", _number(watchdog_interval_seconds(watchdog_interval))]
    if provider and provider != "rule":
        known = _known_providers()
        if provider not in known:
            raise ValueError(f"unknown --provider {provider!r}; choose one of "
                             f"{', '.join(known)}")
        out += ["--provider", provider]
    if model:
        from apyrobo.mcp_server import resolve_planner

        resolve_planner(provider or "rule", model)  # the server's own refusal
        out += ["--model", model]
    return out


def _number(value: float) -> str:
    """``value`` as short text that reads back as the same number."""
    short = f"{value:g}"
    return short if float(short) == value else repr(value)


def _refuse_blank(flag: str, value: str | None, wanted: str) -> None:
    """Refuse a flag given with an empty or all-space value."""
    if value is not None and not value.strip():
        raise ValueError(f"{flag} is empty: give {wanted}, or leave {flag} out")


def _check_robot(robot: str, remote: bool) -> None:
    """Refuse a --robot the server would refuse at start, as it words it.

    With ``remote`` the server runs on another machine, whose installed
    adapters this one cannot see, so only the URI's shape is checked.
    """
    scheme, _, name = robot.partition("://")
    if not name:
        raise ValueError(f"Invalid robot URI: {robot!r}  (expected scheme://name, "
                         "e.g. mock://turtlebot4 or ros2://turtlebot4)")
    if scheme == "vda5050":
        from apyrobo.core.vda5050_adapter import parse_robot_name

        parse_robot_name(name)
    if remote:
        return
    from apyrobo.core.adapters import _ADAPTER_REGISTRY, _load_entry_point_adapter

    if scheme not in _ADAPTER_REGISTRY and _load_entry_point_adapter(scheme) is None:
        available = ", ".join(sorted(_ADAPTER_REGISTRY)) or "(none)"
        raise ValueError(f"No adapter registered for scheme {scheme!r}, so the "
                         f"server would not start. Available: {available}")


def _known_providers() -> list[str]:
    """The ``--provider`` names the server can start with, as ``Agent`` reads them."""
    from apyrobo.llm_models import PROVIDER_ALIASES
    from apyrobo.skills.agent import _PROVIDERS

    return ["rule", "auto", *(name for name in _PROVIDERS if name != "rule"), *PROVIDER_ALIASES]


def _provider(flags: Sequence[str]) -> str | None:
    """The planner ``--provider`` in ``flags`` names, if any (``claude`` is ``llm``)."""
    from apyrobo.llm_models import resolve_provider

    for i, flag in enumerate(flags[:-1]):
        if flag == "--provider":
            return resolve_provider(flags[i + 1])[0]
    return None


def _robot_scheme(flags: Sequence[str]) -> str | None:
    """The scheme of the ``--robot`` URI in ``flags``, if any."""
    for i, flag in enumerate(flags[:-1]):
        if flag == "--robot" and "://" in flags[i + 1]:
            return flags[i + 1].split("://", 1)[0]
    return None


def _extras(flags: Sequence[str]) -> list[str]:
    """The ``apyrobo[...]`` extras the server needs to start with ``flags``."""
    extras = ["llm"] if _provider(flags) in LLM_PROVIDERS else []
    robot = ROBOT_EXTRAS.get(_robot_scheme(flags) or "")
    if robot:
        extras.append(robot[0])
    return extras


def _plugin_adapter(flags: Sequence[str]) -> tuple[str, str] | None:
    """``(scheme, package)`` when ``--robot`` names a third-party adapter.

    A scheme from an installed adapter package (``apyrobo init --adapter``
    makes one) is found through the ``apyrobo.adapters`` entry point of this
    install. ``uvx`` builds a fresh environment with apyrobo alone, so a server
    started that way refuses the scheme at start.
    """
    scheme = _robot_scheme(flags)
    if scheme is None:
        return None
    from importlib.metadata import entry_points

    try:
        eps = entry_points(group="apyrobo.adapters")
    except Exception:  # pragma: no cover - metadata backend issues
        return None
    for ep in eps:
        if ep.name != scheme:
            continue
        dist = getattr(ep, "dist", None)
        package = getattr(dist, "name", None) or ep.value.split(":", 1)[0]
        if package.lower() != "apyrobo":
            return scheme, package
    return None


_GIT_URL = re.compile(r"(?:git\+)?https://github\.com/apyrobo/apyrobo(?:\.git)?/?", re.IGNORECASE)


def installed_git_commit() -> str | None:
    """The commit this ``apyrobo`` was installed from, if it came from our git repo.

    pip and uv record a ``git+`` install in ``direct_url.json`` (PEP 610) with
    the resolved ``commit_id``. Anything else (a PyPI wheel, an editable
    checkout, another repository, unreadable metadata) gives ``None``.
    """
    try:
        from importlib.metadata import distribution

        raw = distribution("apyrobo").read_text("direct_url.json")
        info = json.loads(raw) if raw else None
    except Exception:
        return None
    if not isinstance(info, dict) or not _GIT_URL.fullmatch(str(info.get("url", ""))):
        return None
    vcs = info.get("vcs_info")
    if not isinstance(vcs, dict) or vcs.get("vcs") != "git":
        return None
    commit = vcs.get("commit_id")
    if isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{7,40}", commit):
        return commit
    return None


def _uvx_source(
    version: str | None = None, flags: Sequence[str] = (), commit: str | None = None
) -> list[str]:
    """``uvx`` arguments naming where the package comes from.

    A version that contains ``apyrobo mcp`` on PyPI needs none. Older ones
    install from GitHub, and so does anything unparsable: that form always works.
    When the running install itself came from a commit of the GitHub repo, that
    commit is pinned (``@<sha>``), so the client runs the build just tried
    rather than whatever ``main`` is when it next starts. ``commit`` defaults
    to :func:`installed_git_commit`.
    An LLM ``--provider`` in ``flags`` adds the ``llm`` extra, and a ``--robot``
    in :data:`ROBOT_EXTRAS` adds its own, since uvx installs only what it is
    told to and the server will not start without them.
    """
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", __version__ if version is None else version)
    on_pypi = bool(match) and tuple(map(int, match.groups())) >= FIRST_PYPI_MCP_RELEASE
    if on_pypi:
        source = None
    else:
        pin = installed_git_commit() if commit is None else commit
        source = f"{GIT_SOURCE}@{pin}" if pin else GIT_SOURCE
    extras = _extras(flags)
    if extras:
        package = f"apyrobo[{','.join(extras)}]"
        return ["--from", package if on_pypi else f"{package} @ {source}"]
    if on_pypi:
        return []
    return ["--from", source]


def resolve_launch(
    flags: list[str], launcher: str = "auto", which: Which = find_executable
) -> Launch:
    """Pick the executable and arguments that start ``apyrobo mcp``.

    ``auto`` prefers ``uvx`` (an isolated, always-fresh environment, as in
    docs/mcp.md), then the installed ``apyrobo`` executable: by default the
    one beside the running Python, else the first on ``PATH``.
    """
    if launcher not in LAUNCHERS:
        raise ValueError(f"unknown launcher {launcher!r}; choose one of {', '.join(LAUNCHERS)}")
    uvx_args = [*_uvx_source(flags=flags), "apyrobo", "mcp", *flags]
    apyrobo_args = ["mcp", *flags]
    plugin = _plugin_adapter(flags)
    plugin_note = None
    if plugin:
        scheme, package = plugin
        if launcher == "uvx":
            plugin_note = (
                f"{scheme}:// comes from {package}, which uvx's environment "
                f"does not have, so this server would refuse the robot at "
                f"start. Add --with <{package} from PyPI, git or a local "
                f"path> to the uvx arguments, or use --launcher apyrobo."
            )
        elif launcher == "auto" and which("apyrobo"):
            launcher = "apyrobo"
            plugin_note = (
                f"{scheme}:// comes from {package}, installed here but not in "
                f"the environment uvx would build, so the config starts this "
                f"install's apyrobo."
            )

    if launcher in ("auto", "uvx"):
        uvx = which("uvx")
        if uvx:
            return Launch(str(Path(uvx).resolve()), uvx_args, note=plugin_note)
        if launcher == "uvx":
            return Launch("uvx", uvx_args, note=" ".join(filter(None, [
                "uvx was not found on PATH, so the config uses the bare name "
                "'uvx'. Install uv, then replace it with the output of "
                "'which uvx' (or 'where uvx' on Windows).", plugin_note,
            ])))
    apyrobo = which("apyrobo")
    if apyrobo:
        return Launch(str(Path(apyrobo).resolve()), apyrobo_args, note=plugin_note)
    if launcher == "apyrobo":
        return Launch("apyrobo", apyrobo_args, note=(
            "the apyrobo executable was not found on PATH, so the config uses "
            "the bare name 'apyrobo'. Replace it with its absolute path."
        ))
    return Launch("uvx", uvx_args, note=(
        "neither uvx nor apyrobo was found on PATH, so the config uses the "
        "bare name 'uvx'. Install uv (https://docs.astral.sh/uv/), then "
        "replace 'uvx' with the output of 'which uvx' (or 'where uvx' on "
        "Windows)."
    ))


def _remote_path(path: str, flag: str) -> str:
    if not path.startswith("/"):
        raise ValueError(f"with --ssh, {flag} is a path on the robot and must be "
                         f"absolute, got {path!r}")
    return path


def check_ssh_target(target: str) -> str:
    """Validate ``user@host``, so it can't be read as an ssh option."""
    if target.startswith("-") or not _SSH_TARGET.match(target):
        raise ValueError(f"--ssh expects user@host or a host name, got {target!r}")
    if _HOST_WITH_PORT.match(target):
        raise ValueError(f"--ssh takes no port ({target!r}): give the host a Port "
                         "in ~/.ssh/config and use its name")
    return target


def remote_command(
    flags: list[str], launcher: str = "auto", setup: str | None = None
) -> str:
    """The one string ssh hands to the robot's shell.

    ssh joins its arguments with spaces and the remote shell parses the result,
    so this is quoted here, once. ``setup`` is sourced in bash first, for what a
    non-interactive ssh shell lacks: ROS 2 most of all.
    """
    if launcher == "uvx":
        argv = ["uvx", *_uvx_source(flags=flags), "apyrobo", "mcp", *flags]
    else:
        argv = ["apyrobo", "mcp", *flags]
    command = shlex.join(argv)
    if setup is None:
        return command
    script = f". {shlex.quote(_remote_path(setup, '--ssh-setup'))} && exec {command}"
    return shlex.join(["bash", "-c", script])


def resolve_ssh_launch(
    target: str,
    flags: list[str],
    launcher: str = "auto",
    setup: str | None = None,
    which: Which = shutil.which,
) -> Launch:
    """Start ``apyrobo mcp`` on another machine through this machine's ssh."""
    if launcher not in LAUNCHERS:
        raise ValueError(f"unknown launcher {launcher!r}; choose one of {', '.join(LAUNCHERS)}")
    check_ssh_target(target)
    args = [*SSH_OPTIONS, target, remote_command(flags, launcher, setup)]
    ssh = which("ssh")
    if ssh:
        return Launch(str(Path(ssh).resolve()), args)
    return Launch("ssh", args, note=(
        "ssh was not found on PATH, so the config uses the bare name 'ssh'. "
        "Install an OpenSSH client, then replace it with its absolute path."
    ))


def config_location(client: str, platform: str | None = None) -> str:
    """Where this client keeps its MCP config, in words, for this OS."""
    platform = platform or sys.platform
    if client == "claude-desktop":
        if platform == "darwin":
            return "~/Library/Application Support/Claude/claude_desktop_config.json"
        if platform.startswith("win"):
            return r"%APPDATA%\Claude\claude_desktop_config.json"
        return ("Claude Desktop ships for macOS and Windows only; there the file is "
                "~/Library/Application Support/Claude/claude_desktop_config.json "
                r"(macOS) or %APPDATA%\Claude\claude_desktop_config.json (Windows)")
    if client == "cursor":
        if platform.startswith("win"):
            return r"%USERPROFILE%\.cursor\mcp.json (or .cursor\mcp.json in a project)"
        return "~/.cursor/mcp.json (or .cursor/mcp.json in a project)"
    if client == "claude-code":
        return "run the command in a terminal; Claude Code stores it for you"
    if client == "codex":
        return "run the command in a terminal; Codex writes it to its config.toml for you"
    if client == "gemini":
        return "~/.gemini/settings.json (or .gemini/settings.json in a project)"
    if client == "antigravity":
        # Antigravity's MCP docs (CLI tab) name these two files.
        return ("~/.gemini/config/mcp_config.json "
                "(or <workspace>/.agents/mcp_config.json for one workspace)")
    if client == "cline":
        # Cline's docs name the CLI's file (and its env override); the VS Code
        # extension opens its own file from the MCP Servers panel.
        return ("~/.cline/data/settings/cline_mcp_settings.json for the Cline CLI "
                "(or the file $CLINE_MCP_SETTINGS_PATH names); in the VS Code "
                "extension, MCP Servers > Configure > 'Configure MCP Servers'")
    if client == "windsurf":
        # Windsurf's docs (llms-full.txt) give this file for Cascade, with "~"
        # and no per-OS path, so say no more than that.
        return "~/.codeium/windsurf/mcp_config.json"
    if client == "zed":
        # Zed's MCP docs name no path, only the command that opens the file.
        return "your Zed settings file (in Zed, run 'zed: open settings file')"
    if client == "lmstudio":
        # LM Studio's MCP docs (lmstudio.ai/docs/app/mcp) and its 0.3.17 post
        # name this file, opened in the app from Program > Install > Edit mcp.json.
        where = "(in LM Studio: Program > Install > Edit mcp.json)"
        if platform.startswith("win"):
            return r"%USERPROFILE%\.lmstudio\mcp.json " + where
        return "~/.lmstudio/mcp.json " + where
    if client == "goose":
        # Goose's config-files guide names these two files.
        if platform.startswith("win"):
            return r"%APPDATA%\Block\goose\config\config.yaml"
        return "~/.config/goose/config.yaml"
    if client == "vscode":
        # VS Code's MCP configuration reference names this user file, under
        # $COPILOT_HOME when that is set, as the place for new setups.
        return ("~/.copilot/mcp-config.json "
                "(or $COPILOT_HOME/mcp-config.json if COPILOT_HOME is set)")
    raise ValueError(f"unknown client {client!r}; choose one of {', '.join(CLIENTS)}")


def render(client: str, launch: Launch, name: str = "apyrobo",
           platform: str | None = None) -> str:
    """The text to paste: JSON for desktop clients, Gemini, Cline, Windsurf, Zed, LM Studio;
    YAML for Goose; a command for Claude Code or Codex."""
    platform = platform or sys.platform
    if client in ("claude-desktop", "cursor", "gemini", "antigravity", "windsurf", "lmstudio"):
        # Gemini CLI's settings.json, Antigravity CLI's mcp_config.json,
        # Windsurf Cascade's mcp_config.json and LM Studio's mcp.json (which
        # "follows Cursor's mcp.json notation") take the same command/args entry
        # under "mcpServers" (env is optional). Never
        # "trust": true, which skips Gemini's confirmation before every tool call.
        block = {"mcpServers": {name: {"command": launch.command, "args": launch.args}}}
        return json.dumps(block, indent=2)
    if client == "cline":
        # Cline's stdio entry: command, args, env, disabled, autoApprove. An
        # explicit empty autoApprove keeps every tool behind Cline's approval.
        entry = {"command": launch.command, "args": launch.args, "disabled": False,
                 "autoApprove": []}
        return json.dumps({"mcpServers": {name: entry}}, indent=2)
    if client == "zed":
        # Zed's settings take {"context_servers": {name: {command, args, env}}}.
        entry = {"command": launch.command, "args": launch.args, "env": {}}
        return json.dumps({"context_servers": {name: entry}}, indent=2)
    if client == "goose":
        # Goose's config.yaml lists servers under "extensions"; a stdio one
        # takes name, type, cmd, args, enabled, timeout (seconds) and envs.
        entry = {"name": name, "type": "stdio", "cmd": launch.command,
                 "args": list(launch.args), "enabled": True, "timeout": 300, "envs": {}}
        return yaml.safe_dump({"extensions": {name: entry}}, sort_keys=False,
                              default_flow_style=False).rstrip("\n")
    if client == "vscode":
        entry = {"type": "stdio", "command": launch.command, "args": launch.args,
                 "tools": ["*"]}
        return json.dumps({"mcpServers": {name: entry}}, indent=2)
    if client in ADD_COMMANDS:
        # Both take ``<cli> mcp add <name> -- <command> [args...]``; Codex's
        # usage is ``codex mcp add [OPTIONS] <NAME> (--url <URL> | -- <COMMAND>...)``.
        argv = [ADD_COMMANDS[client], "mcp", "add", name, "--", launch.command, *launch.args]
        if platform.startswith("win"):
            return subprocess.list2cmdline(argv)
        return shlex.join(argv)
    raise ValueError(f"unknown client {client!r}; choose one of {', '.join(CLIENTS)}")


def gemini_add_command(launch: Launch, name: str = "apyrobo",
                       platform: str | None = None) -> str:
    """The ``gemini mcp add`` line for the same server, user scope.

    Gemini CLI's usage is ``gemini mcp add [options] <name> <commandOrUrl>
    [args...]`` and its own example puts ``--`` before the server's flags, so
    they are not read as Gemini's. ``-s user`` because its default scope is
    the current project. Never ``--trust``.
    """
    platform = platform or sys.platform
    argv = ["gemini", "mcp", "add", "-s", "user", name, launch.command, "--", *launch.args]
    if platform.startswith("win"):
        return subprocess.list2cmdline(argv)
    return shlex.join(argv)


def cline_add_command(launch: Launch, name: str = "apyrobo",
                      platform: str | None = None) -> str:
    """The ``cline mcp add`` line for the same server.

    Cline CLI's docs give ``cline mcp add <name> --yes -- <command> <args...>``;
    without ``--yes`` it opens its wizard instead.
    """
    platform = platform or sys.platform
    argv = ["cline", "mcp", "add", name, "--yes", "--", launch.command, *launch.args]
    if platform.startswith("win"):
        return subprocess.list2cmdline(argv)
    return shlex.join(argv)


def goose_session_command(launch: Launch, platform: str | None = None) -> str:
    """The one-off ``goose session --with-extension`` line for the same server.

    Goose takes the whole server command as one string after
    ``--with-extension`` and keeps it for that session only.
    """
    platform = platform or sys.platform
    if platform.startswith("win"):
        server = subprocess.list2cmdline([launch.command, *launch.args])
        return subprocess.list2cmdline(["goose", "session", "--with-extension", server])
    server = shlex.join([launch.command, *launch.args])
    return shlex.join(["goose", "session", "--with-extension", server])


def hints(client: str, launch: Launch, platform: str | None = None,
          name: str = "apyrobo") -> list[str]:
    """Short lines for stderr: where it goes and what to do next."""
    lines = []
    if launch.note:
        lines.append(f"Note: {launch.note}")
    if client == "claude-code":
        lines.append("Run the command above in a terminal.")
    elif client == "codex":
        lines.append("Run the command above in a terminal. Codex writes the entry to "
                     "its config.toml; 'codex mcp list' shows it.")
    else:
        lines.append(f"Merge this into: {config_location(client, platform)}")
        key = {"zed": "context_servers", "goose": "extensions"}.get(client, "mcpServers")
        lines.append(f"Keep any other servers already under \"{key}\".")
    if client == "zed":
        lines.append("Zed 0.224 and later asks before each tool call, move_to included, "
                     "while agent.tool_permissions.default is \"confirm\" (its default); "
                     "don't set it or \"mcp:" + name + ":move_to\" to \"allow\".")
    if client == "gemini":
        lines.append("Or run instead: " + gemini_add_command(launch, name, platform))
        lines.append("Leave \"trust\" unset (and no --trust): it skips Gemini's "
                     "confirmation before every tool call, move_to included.")
    if client == "antigravity":
        lines.append("Antigravity CLI's docs name no 'mcp add' command: edit the file, "
                     "then run /mcp in its prompt to reload it and check the server "
                     "is connected.")
        lines.append("Antigravity asks before each MCP tool call by default (\"Ask\" mode); "
                     "don't add a permission that allows mcp(" + name + "/move_to) "
                     "without asking.")
    if client == "cline":
        lines.append("Or, with the Cline CLI, run instead: "
                     + cline_add_command(launch, name, platform))
        lines.append("Keep move_to, rotate and execute_task out of \"autoApprove\" "
                     "(Cline's docs: limit it to safe tools).")
    if client == "windsurf":
        lines.append("This entry is for Windsurf's Cascade agent; Devin Local reads a "
                     "different file, which this command does not print.")
    if client == "lmstudio":
        lines.append("Built from LM Studio's docs, not tried in LM Studio itself.")
    if client == "goose":
        lines.append("Or, for one session only, run: " + goose_session_command(launch, platform))
        lines.append("Built from Goose's docs, not tried in Goose itself.")
    if client == "vscode":
        lines.append("An older VS Code setup with .vscode/mcp.json: paste the same "
                     "entry under its top-level \"servers\" key instead, without "
                     "\"tools\".")
    if client == "claude-desktop":
        lines.append("Then fully quit Claude Desktop (menu bar or system tray) "
                     "and open it again; it reads the config only at start-up.")
    return lines


def ssh_hints(target: str, robot: str | None) -> list[str]:
    """What an ssh config needs that a local one does not."""
    lines = [
        f"Needs key-based login, with no passphrase prompt: 'ssh -o BatchMode=yes "
        f"{target} true' must work from this machine.",
        "The server runs on the robot, so apyrobo must be installed there and any "
        "--policy-file path is the robot's.",
    ]
    if not robot:
        lines.append("No --robot given, so the server on the robot uses its default, "
                     "mock://turtlebot4.")
    return lines


def launches_uvx(launch: Launch) -> bool:
    """Whether this launch starts the server through ``uvx``.

    Local configs name ``uvx`` as the command; an ssh config carries the remote
    command as its last argument, with ``uvx`` at the front of it, or after
    ``exec`` when ``--ssh-setup`` wraps it in ``bash -c``.
    """
    if Path(launch.command).stem == "uvx":
        return True
    if not launch.args:
        return False
    words = shlex.split(launch.args[-1])
    if words[:2] == ["bash", "-c"] and len(words) == 3 and " && exec " in words[2]:
        # --ssh-setup wraps the command: bash -c '. SETUP && exec <command>'
        words = shlex.split(words[2].split(" && exec ", 1)[1])
    return words[:1] == ["uvx"]


def ros2_hints(robot: str | None, launch: Launch, ssh: str | None = None,
               ssh_setup: str | None = None, client: str | None = None,
               name: str = "apyrobo") -> list[str]:
    """What a ``ros2://`` config needs beyond the flags, for stderr.

    Over ssh the server runs on the robot, so ROS 2 is sourced there with
    ``--ssh-setup``; wrapping the laptop-side command in ``bash -c 'source …'``
    would source a ROS 2 the laptop may not have. Claude Code and Codex get a
    command line, not JSON, so they get the wrapped command line to run.
    """
    if not robot or not robot.startswith("ros2://"):
        return []
    lines = []
    if not ssh and client in ADD_COMMANDS:
        inner = shlex.join([launch.command, *launch.args])
        wrapped = shlex.join([ADD_COMMANDS[client], "mcp", "add", name, "--", "bash", "-c",
                              f"source /opt/ros/<distro>/setup.bash && exec {inner}"])
        lines.append(
            "ros2:// needs a sourced ROS 2 environment, and a client starts the "
            "server with its own, not your shell's: run this instead, with "
            f"<distro> set to yours (jazzy, humble, ...): {wrapped}"
        )
    elif not ssh and client == "goose":
        lines.append(
            "ros2:// needs a sourced ROS 2 environment, and a client starts the "
            "server with its own, not your shell's: wrap the command as "
            "cmd: bash with args: [-c, \"source /opt/ros/<distro>/setup.bash && "
            "exec <the command above>\"]."
        )
    elif not ssh:
        lines.append(
            "ros2:// needs a sourced ROS 2 environment, and a client starts the "
            "server with its own, not your shell's: wrap the command as "
            "\"command\": \"bash\" with \"args\": [\"-c\", \"source "
            "/opt/ros/<distro>/setup.bash && exec <the command above>\"]."
        )
    elif not ssh_setup:
        lines.append(
            "ros2:// needs a sourced ROS 2 environment on the robot, and a "
            "non-interactive ssh shell has not sourced it: add "
            "--ssh-setup /opt/ros/<distro>/setup.bash."
        )
    if launches_uvx(launch):
        lines.append(
            "uvx runs in an isolated environment, which rclpy reaches through "
            "PYTHONPATH but the apt-installed numpy and transforms3d do not, "
            "and uv may pick a Python rclpy was not built for. Add "
            "--no-managed-python --python 3.12 (3.10 on Humble) "
            "--with 'numpy<2' --with transforms3d."
        )
    lines.append("The ros2:// section and troubleshooting in docs/mcp.md have the detail.")
    return lines


# ``apyrobo mcp``'s own --robot default; the server falls back to it anyway.
_DEFAULT_ROBOT = "mock://turtlebot4"


def _merged_flags(args: argparse.Namespace) -> dict:
    """Server flags given on either side of "config".

    ``apyrobo mcp --max-speed 0.5 config cursor`` must not print a config
    without the limit. A flag after "config" wins over the same flag before
    it; zones from both sides are kept.
    """
    def pick(name: str):
        value = getattr(args, f"cfg_{name}", None)
        return value if value is not None else getattr(args, name, None)

    robot = getattr(args, "cfg_robot", None)
    if robot is None:
        parent = getattr(args, "robot", None)
        robot = parent if parent is not None and parent != _DEFAULT_ROBOT else None
    return {
        "robot": robot,
        "policy": pick("policy"),
        "policy_file": pick("policy_file"),
        "max_speed": pick("max_speed"),
        "no_go": list(getattr(args, "no_go", None) or [])
        + list(getattr(args, "cfg_no_go", None) or []),
        "allow_area": list(getattr(args, "allow_area", None) or [])
        + list(getattr(args, "cfg_allow_area", None) or []),
        "confirm_moves": bool(
            getattr(args, "confirm_moves", False) or getattr(args, "cfg_confirm_moves", False)
        ),
        "audit_log": pick("audit_log"),
        "provider": pick("provider"),
        "model": pick("model"),
        "max_move_seconds": pick("max_move_seconds"),
        "check_zones_during_move": bool(
            getattr(args, "check_zones_during_move", False)
            or getattr(args, "cfg_check_zones_during_move", False)
        ),
        "watchdog_interval": pick("watchdog_interval"),
    }


def _check_llm_installed(flags: Sequence[str], launch: Launch) -> None:
    """Refuse a config whose server would stop at start for want of litellm.

    Only for this install's own ``apyrobo``: uvx adds the extra itself, and
    another executable may sit in a Python this process cannot look into.
    """
    provider = _provider(flags)
    if provider not in LLM_PROVIDERS or launch.command != _own_script():
        return
    if importlib.util.find_spec("litellm") is None:
        raise ValueError(
            f"--provider {provider} needs litellm, which this install does not "
            "have, so the server would not start. Install it with: "
            "pip install 'apyrobo[llm]', or use --launcher uvx"
        )


def _check_robot_extra_installed(flags: Sequence[str], launch: Launch) -> None:
    """Refuse a config whose server would stop for want of the robot's package.

    Only for this install's own ``apyrobo``, as in :func:`_check_llm_installed`.
    """
    scheme = _robot_scheme(flags)
    if scheme not in ROBOT_EXTRAS or launch.command != _own_script():
        return
    extra, package, module = ROBOT_EXTRAS[scheme]
    if importlib.util.find_spec(module) is None:
        raise ValueError(
            f"{scheme}:// needs {package}, which this install does not have, so "
            f"the server would not start. Install it with: "
            f"pip install 'apyrobo[{extra}]', or use --launcher uvx"
        )


def robot_extra_hints(flags: Sequence[str], launch: Launch) -> list[str]:
    """Which extra to install where this process cannot check for it.

    That is an ``apyrobo`` on another machine (``--ssh``) or in another Python;
    uvx installs the extra itself.
    """
    scheme = _robot_scheme(flags)
    if scheme not in ROBOT_EXTRAS or launches_uvx(launch) or launch.command == _own_script():
        return []
    package = ROBOT_EXTRAS[scheme][1]
    return [f"{scheme}:// needs {package} beside the apyrobo this config starts: "
            f"pip install 'apyrobo[{','.join(_extras(flags))}]' there."]


def _server_name(name: str | None, client: str | None = None) -> str:
    """The ``--name`` to print; a blank one or one with outer spaces is refused.

    Gemini CLI names tools ``mcp_<server>_<tool>`` and splits on the first
    underscore, so its docs say a server name must not contain one.
    """
    if name is None:
        return "apyrobo"
    if not name.strip():
        raise ValueError("--name is empty: give the name the client should show, "
                         "e.g. --name apyrobo, or leave --name out")
    if name != name.strip():
        raise ValueError(f"--name {name!r} starts or ends with a space, which the "
                         f"client would keep; use --name {name.strip()!r}")
    if client == "gemini" and "_" in name:
        raise ValueError(f"--name {name!r} has an underscore, which Gemini CLI does not "
                         f"allow in server names; use --name {name.replace('_', '-')!r}")
    return name


def main(args: argparse.Namespace, stdout: TextIO | None = None,
         stderr: TextIO | None = None, which: Which = find_executable) -> int:
    """Entry point for ``apyrobo mcp config``. Returns the exit code."""
    stdout = stdout or sys.stdout
    stderr = stderr or sys.stderr
    ssh = getattr(args, "cfg_ssh", None)
    setup = getattr(args, "cfg_ssh_setup", None)
    flags_in = _merged_flags(args)
    robot = flags_in["robot"]
    try:
        if ssh is not None and not ssh.strip():
            raise ValueError("--ssh is empty: give user@host or a host name, "
                             "or leave --ssh out for a config on this machine")
        if setup is not None and not setup.strip():
            raise ValueError("--ssh-setup is empty: give the absolute path of a script "
                             "on the robot, e.g. /opt/ros/jazzy/setup.bash, or leave it out")
        if setup and not ssh:
            raise ValueError("--ssh-setup needs --ssh")
        name = _server_name(getattr(args, "name", None), args.client)
        if flags_in["confirm_moves"] and args.client in NO_ELICITATION:
            raise ValueError(NO_ELICITATION[args.client])
        flags = server_args(**flags_in, remote=bool(ssh))
        launcher = getattr(args, "launcher", "auto") or "auto"
        if ssh:
            launch = resolve_ssh_launch(ssh, flags, launcher, setup, which)
        else:
            launch = resolve_launch(flags, launcher, which)
            _check_llm_installed(flags, launch)
            _check_robot_extra_installed(flags, launch)
        client = args.client
        text = render(client, launch, name=name)
        notes = hints(client, launch, name=name)
        if ssh:
            notes += ssh_hints(ssh, robot)
        notes += robot_extra_hints(flags, launch)
        notes += ros2_hints(robot, launch, ssh, setup, client=client, name=name)
    except ValueError as exc:
        print(f"Error: {exc}", file=stderr)
        return 1
    print(text, file=stdout)
    for line in notes:
        print(line, file=stderr)
    return 0


__all__ = [
    "ADD_COMMANDS", "CLIENTS", "GIT_SOURCE", "LAUNCHERS", "Launch", "NO_ELICITATION",
    "ROBOT_EXTRAS", "SSH_OPTIONS", "check_ssh_target", "config_location", "gemini_add_command",
    "hints", "installed_git_commit", "launches_uvx", "main",
    "remote_command", "render",
    "resolve_launch", "resolve_ssh_launch", "robot_extra_hints", "ros2_hints", "server_args",
    "ssh_hints",
]
