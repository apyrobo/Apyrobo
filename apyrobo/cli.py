#!/usr/bin/env python3
"""
APYROBO CLI — command-line interface for robot discovery, planning, and execution.

Usage:
    python -m apyrobo.cli discover mock://turtlebot4
    python -m apyrobo.cli plan "deliver from (1, 1) to (5, 1)" --robot mock://tb4
    python -m apyrobo.cli execute "go to (3, 2)" --robot mock://tb4
    python -m apyrobo.cli skills --list
    python -m apyrobo.cli config --generate > apyrobo.yaml
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import json
import logging
import math
import signal
import subprocess
import sys
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apyrobo.core.robot import Robot
from apyrobo.core.schemas import TaskStatus
from apyrobo.skills.agent import Agent
from apyrobo.skills.skill import Skill, BUILTIN_SKILLS
from apyrobo.skills.executor import SkillStatus
from apyrobo.skills.package import SkillPackage
from apyrobo.skills.registry import SkillRegistry, PackageConflict
from apyrobo.safety.enforcer import SafetyEnforcer, SafetyPolicy
from apyrobo.safety.confidence import ConfidenceEstimator
from apyrobo.config import ApyroboConfig
from apyrobo.llm_models import DEFAULT_ANTHROPIC_MODEL, DEFAULT_OPENAI_MODEL


# ---------------------------------------------------------------------------
# Provider name resolution
# ---------------------------------------------------------------------------

# Friendly short-names and their (provider, model) translations.
_PROVIDER_ALIASES: dict[str, tuple[str, str]] = {
    "anthropic": ("llm", DEFAULT_ANTHROPIC_MODEL),
    "claude": ("llm", DEFAULT_ANTHROPIC_MODEL),
    "openai": ("llm", DEFAULT_OPENAI_MODEL),
    "gpt": ("llm", DEFAULT_OPENAI_MODEL),
    "gpt4": ("llm", DEFAULT_OPENAI_MODEL),
    "gpt-4": ("llm", DEFAULT_OPENAI_MODEL),
    "ollama": ("llm", "ollama/llama3"),
}

_PROVIDER_TABLE = f"""\
  Provider name       Equivalent to
  ─────────────────────────────────────────────────────────────
  rule                Built-in rule-based planner (no API key)
  llm                 LiteLLM provider — set --model explicitly
  tool_calling        LLM with structured tool-calling
  multi_turn          Rule planner that asks about a vague task (no API key)
  anthropic           llm --model {DEFAULT_ANTHROPIC_MODEL}
  claude              llm --model {DEFAULT_ANTHROPIC_MODEL}
  openai              llm --model {DEFAULT_OPENAI_MODEL}
  gpt                 llm --model {DEFAULT_OPENAI_MODEL}
  ollama              llm --model ollama/llama3

  For LLM providers, set the matching env var:
    ANTHROPIC_API_KEY   for Anthropic models
    OPENAI_API_KEY      for OpenAI models
"""


def _count(n: int, word: str) -> str:
    """``1 skill``, ``2 skills``, ``0 failures``: a count with its noun."""
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _resolve_provider(provider: str, model: str | None = None) -> tuple[str, str | None]:
    """Expand friendly aliases to (provider, model). Returns (provider, model)."""
    alias = _PROVIDER_ALIASES.get(provider.lower())
    if alias:
        resolved_provider, default_model = alias
        return resolved_provider, model or default_model
    return provider, model


_MODEL_HELP = (
    "LiteLLM model for --provider llm or tool_calling, e.g. "
    f"{DEFAULT_ANTHROPIC_MODEL} (reads ANTHROPIC_API_KEY) or {DEFAULT_OPENAI_MODEL} "
    "(reads OPENAI_API_KEY); overrides --profile"
)

# Providers that plan without a model: --model means nothing to them.
_MODELLESS_PROVIDERS = frozenset({"rule", "multi_turn"})


def _plan_agent_or_exit(args: argparse.Namespace) -> Agent:
    """The Agent for plan and execute: --provider, --model, then --profile.

    --model with a provider that takes no model (rule, multi_turn) is an
    error (exit 2) rather than silently ignored, so nobody believes a model
    planned when the rule planner did. A --profile model is only passed to a
    provider that takes one.
    """
    explicit = getattr(args, "model", None)
    if explicit and args.provider.lower() in _MODELLESS_PROVIDERS:
        print(
            f"Error: --model needs an LLM provider; --provider {args.provider} plans "
            f"without a model. Use --provider llm --model {explicit}.",
            file=sys.stderr,
        )
        sys.exit(2)
    provider, model = _resolve_provider(args.provider, explicit or _profile_model_or_exit(args))
    if provider.lower() in _MODELLESS_PROVIDERS:
        model = None
    try:
        return Agent(provider=provider, **({"model": model} if model else {}))
    except ValueError as exc:
        print(f"Error: {exc}\n\nAvailable providers:\n{_PROVIDER_TABLE}", file=sys.stderr)
        sys.exit(1)


def _profile_model_or_exit(args: argparse.Namespace) -> str | None:
    """The LiteLLM model string of --profile, or None when no profile is given.

    An unknown profile name is an error (exit 2) rather than a silent fall
    back to cpu-only, so a typo cannot pick a different model.
    """
    name = getattr(args, "profile", None)
    if not name:
        return None
    from apyrobo.profiles import ProfileRegistry

    registry = ProfileRegistry()
    profile = registry.get(name)
    if profile is None:
        print(
            f"Error: unknown profile {name!r}. Available: {', '.join(registry.names())}",
            file=sys.stderr,
        )
        sys.exit(2)
    return profile.litellm_model


def _discover_or_exit(uri: str) -> Robot:
    """Robot.discover(uri), or a one-line error and exit 1 instead of a traceback.

    A typo in --robot (no scheme, an unknown scheme, a missing name) is the
    most common first mistake; it gets the same message test-skill and
    dashboard print, not a Python stack.
    """
    try:
        return Robot.discover(uri)
    except Exception as exc:
        print(f"Error: could not connect to {uri!r}: {exc}", file=sys.stderr)
        sys.exit(1)


def cmd_discover(args: argparse.Namespace) -> None:
    """Discover a robot and show its capabilities."""
    robot = _discover_or_exit(args.uri)
    caps = robot.capabilities()

    print(f"Robot: {caps.name}")
    print(f"  ID:         {caps.robot_id}")
    print(f"  Max speed:  {caps.max_speed} m/s")
    print(f"  Metadata:   {caps.metadata}")
    print()
    print("Capabilities:")
    for c in caps.capabilities:
        print(f"  - {c.name} ({c.capability_type.value}): {c.description}")
    print()
    print("Sensors:")
    for s in caps.sensors:
        topic = f" → {s.topic}" if s.topic else ""
        hz = f" @ {s.hz}Hz" if s.hz else ""
        print(f"  - {s.sensor_id} ({s.sensor_type.value}){topic}{hz}")
    print()
    print("Joints:")
    if caps.joints:
        for j in caps.joints:
            print(f"  - {j.name} ({j.joint_id})")
    else:
        print("  (none)")


def _rule_plan_check(
    agent: Any, robot: Any, enforcer: Any, uri: str, task: str, graph: Any
) -> tuple[Any, str, str | None]:
    """Hold a rule-planner plan to the checks ``apyrobo mcp`` makes.

    The rule planner drives to one place per step and falls back to a status
    report on a task it does not recognise, so on its own it can drop a
    waypoint, or end in "completed" with nothing done. ``apyrobo mcp`` refuses
    such tasks; this gives ``plan``, ``execute`` and ``listen`` the same checks.

    Returns the graph to show, the task text to run (coordinates spelled the
    way the planner reads them) and why the task was not planned, or None.
    """
    from apyrobo.skills.agent import RuleBasedProvider

    if not isinstance(getattr(agent, "planned_by", None), RuleBasedProvider):
        return graph, task, None
    from apyrobo.mcp_server import RobotToolbox

    toolbox = RobotToolbox(robot, enforcer, agent, uri)
    graph, plan = toolbox._plan(task)
    text = task
    if isinstance(getattr(agent, "provider", None), RuleBasedProvider):
        text = toolbox._rule_planner_text(task)
    reason = plan.get("reason")
    if reason is not None:
        from apyrobo.skills.agent import MCP_OTHER_TASKS_HINT, fallback_hint

        hint = fallback_hint(agent)
        if hint:
            reason = reason.replace(MCP_OTHER_TASKS_HINT, hint)
        # The MCP wording names MCP tools and the server; say it for the CLI.
        reason = reason.replace(
            "use move_to and rotate directly, or start the server with --provider llm",
            "use --provider llm",
        )
    return graph, text, reason


# The planner's own warnings when it refuses a task. plan and execute print the
# refusal themselves, so without -v these lines only repeat it.
_PLANNER_REFUSAL_LOGS = (
    "RuleBasedProvider: not planning %r: %s",
    "RuleBasedProvider: no matching pattern for %r, returning status",
    "Agent: task not planned: %s",
)


class _DropPlannerRefusalLogs(logging.Filter):
    """Drop the planner's refusal warnings; every other record passes."""

    def filter(self, record: logging.LogRecord) -> bool:
        return record.msg not in _PLANNER_REFUSAL_LOGS


@contextlib.contextmanager
def _refusal_said_once(args: argparse.Namespace) -> Iterator[None]:
    """While planning, leave the refusal to the command's own message.

    With -v/--verbose the warnings are logged as before. Python callers of
    Agent never pass through here, so they keep the warning.
    """
    if getattr(args, "verbose", False):
        yield
        return
    agent_logger = logging.getLogger("apyrobo.skills.agent")
    drop = _DropPlannerRefusalLogs()
    agent_logger.addFilter(drop)
    try:
        yield
    finally:
        agent_logger.removeFilter(drop)


def cmd_plan(args: argparse.Namespace) -> None:
    """Plan a task and show the skill graph (without executing)."""
    robot = _discover_or_exit(args.robot)
    agent = _plan_agent_or_exit(args)
    with _refusal_said_once(args):
        graph = agent.plan(args.task, robot)
        graph, _, reason = _rule_plan_check(
            agent, robot, SafetyEnforcer(robot), args.robot, args.task, graph
        )

    print(f"Task: {args.task!r}")
    if reason is not None:
        print(reason)
        sys.exit(1)
    print(f"Plan: {_count(len(graph), 'skill')}")
    print()

    order = graph.get_execution_order()
    for i, skill in enumerate(order, 1):
        params = graph.get_parameters(skill.skill_id)
        print(f"  {i}. {skill.name} ({skill.skill_id})")
        if params:
            for k, v in params.items():
                print(f"       {k}: {v}")

    # Confidence check
    estimator = ConfidenceEstimator()
    report = estimator.assess(graph, robot)
    print()
    print(f"Confidence: {report.confidence:.0%} (risk: {report.risk_level})")
    if report.risks:
        for r in report.risks:
            print(f"  ⚠ {r.name}: {r.description}")
    print(f"Proceed: {'yes' if report.can_proceed else 'NO — too risky'}")

    # ST-01: Sim-to-real validation
    if getattr(args, "simulate", False):
        from apyrobo.skills.simtoreal import SimToRealTransfer
        sim_uri = getattr(args, "sim_robot", None) or args.robot
        real_uri = getattr(args, "real_robot", None)
        auto_deploy = getattr(args, "auto_deploy", False)
        transfer = SimToRealTransfer(sim_adapter_uri=sim_uri, real_adapter_uri=real_uri)
        print()
        print(f"Running simulation on {sim_uri!r} …")
        sim_result, deployed = transfer.run(graph, auto_deploy=auto_deploy)
        status_str = "SUCCESS" if sim_result.success else "FAILED"
        print(f"Simulation: {status_str} "
              f"({sim_result.steps_completed}/{sim_result.steps_total} steps)")
        if sim_result.failures:
            for f in sim_result.failures:
                print(f"  ✗ {f}")
        if auto_deploy:
            if deployed:
                print(f"Deployed to real robot {real_uri!r}: YES")
            else:
                print("Deployed to real robot: NO (sim failed or no real-robot URI)")


def cmd_execute(args: argparse.Namespace) -> None:
    """Plan and execute a task with live output."""
    max_speed = args.max_speed
    if not (isinstance(max_speed, (int, float)) and math.isfinite(max_speed) and max_speed > 0):
        print(f"Error: --max-speed must be a positive number, got {max_speed!r}", file=sys.stderr)
        sys.exit(2)

    robot = _discover_or_exit(args.robot)

    # Safety: every motion of the task goes through the enforcer, so
    # --max-speed caps the speed the robot is actually sent.
    policy = SafetyPolicy(max_speed=max_speed)
    enforcer = SafetyEnforcer(robot, policy=policy)

    # Agent
    agent = _plan_agent_or_exit(args)

    # Confidence check
    with _refusal_said_once(args):
        graph = agent.plan(args.task, robot)
        graph, task, reason = _rule_plan_check(
            agent, robot, enforcer, args.robot, args.task, graph
        )
    if reason is not None:
        # Not a confidence call, so --force does not override it.
        print(f"Task:       {args.task!r}")
        print(reason)
        sys.exit(1)
    estimator = ConfidenceEstimator()
    report = estimator.assess(graph, robot)

    print(f"Task:       {args.task!r}")
    print(f"Robot:      {robot.robot_id}")
    print(f"Confidence: {report.confidence:.0%} (risk: {report.risk_level})")
    if report.risks:
        for r in report.risks:
            print(f"  ⚠ {r.name}: {r.description}")

    if not report.can_proceed and not args.force:
        print("\nAborted — confidence too low. Use --force to override.")
        sys.exit(1)

    print()
    print("Executing...")
    print("-" * 50)

    t0 = time.time()

    def on_event(event):
        elapsed = time.time() - t0
        icon = {
            SkillStatus.PENDING: "⏳",
            SkillStatus.RUNNING: "🔄",
            SkillStatus.COMPLETED: "✅",
            SkillStatus.FAILED: "❌",
        }.get(event.status, "  ")
        print(f"  {icon} [{elapsed:5.1f}s] {event.skill_id}: {event.message}")

    result = agent.execute(task=task, robot=enforcer, on_event=on_event)
    duration = time.time() - t0

    print("-" * 50)
    print(f"Result: {result.status.value}")
    print(f"  Steps:    {result.steps_completed}/{result.steps_total}")
    print(f"  Duration: {duration:.1f}s")
    if result.error:
        print(f"  Error:    {result.error}")

    robot.stop()

    if result.status != TaskStatus.COMPLETED:
        sys.exit(1)


def cmd_skills(args: argparse.Namespace) -> None:
    """List available skills (the default), or export one as JSON."""
    if args.list or not args.export:
        print("Built-in Skills:")
        for skill in BUILTIN_SKILLS.values():
            print(f"  {skill.skill_id}")
            print(f"    Name: {skill.name}")
            print(f"    Capability: {skill.required_capability.value}")
            print(f"    Description: {skill.description}")
            if skill.preconditions:
                print(f"    Preconditions: {[c.name for c in skill.preconditions]}")
            if skill.postconditions:
                print(f"    Postconditions: {[c.name for c in skill.postconditions]}")
            print()
        _print_installed_skills()

    if args.export:
        skill = BUILTIN_SKILLS.get(args.export)
        if skill is None:
            known = ", ".join(sorted(BUILTIN_SKILLS)) or "(none)"
            print(f"Unknown skill: {args.export}. Known skills: {known}", file=sys.stderr)
            sys.exit(1)
        print(skill.to_json())


def _print_installed_skills() -> None:
    """List the skills that installed skill packages add, if any.

    These are the ``apyrobo.skills`` entry points ``apyrobo test-skill`` loads
    (the layout ``apyrobo init <name>`` scaffolds), so a skill a user just
    installed shows up here too.
    """
    from apyrobo.skills.decorators import get_decorated_skills
    from apyrobo.skills.handlers import _DEFAULT_REGISTRY

    before = set(_DEFAULT_REGISTRY.skill_ids()) | set(get_decorated_skills())
    packages = _load_skill_entry_points()
    decorated = get_decorated_skills()
    after = set(_DEFAULT_REGISTRY.skill_ids()) | set(decorated)
    added = sorted(after - before - set(BUILTIN_SKILLS))
    if not packages:
        return
    print(f"Installed skill packages: {', '.join(sorted(packages))}")
    if not added:
        print("  (no skills registered)")
    for skill_id in added:
        print(f"  {skill_id}")
        if skill_id in decorated:
            print(f"    Description: {decorated[skill_id][0].description}")
    print()


def cmd_config(args: argparse.Namespace) -> None:
    """Generate or show configuration."""
    if args.generate:
        config = ApyroboConfig()
        print(config.to_yaml())
    elif args.file:
        config = _load_config_or_exit(args.file, "--file")
        print(config)
        print()
        print(config.to_yaml())
    else:
        env_path = os.environ.get("APYROBO_CONFIG")
        if env_path:
            config = _load_config_or_exit(env_path, "APYROBO_CONFIG")
        else:
            config = ApyroboConfig.from_env()
        print(config)
    _print_config_scope(config)


def _print_config_scope(config: ApyroboConfig) -> None:
    """Say on stderr which commands read this config, so stdout stays pipeable.

    Only Python code that loads ApyroboConfig uses it; the CLI commands that
    move a robot take their robot and limits from their own flags.
    """
    max_speed = config.get("safety.max_speed", 1.5)
    print(
        "Note: apyrobo mcp, execute and plan do not read this config; it is for "
        "Python code that calls ApyroboConfig.from_file() or from_env().",
        file=sys.stderr,
    )
    print(
        f"To limit motion from the CLI: apyrobo mcp --max-speed {max_speed} "
        "(zones: --no-go or --policy-file), apyrobo execute --max-speed "
        f"{max_speed}",
        file=sys.stderr,
    )


def _load_config_or_exit(path: str, source: str) -> ApyroboConfig:
    """Load a config file the user named, or print one error line and exit 1.

    ApyroboConfig.from_file falls back to defaults for a missing file; when the
    user named the file, showing defaults would look like their settings.
    """
    if not os.path.isfile(path):
        what = "is a directory" if os.path.isdir(path) else "not found"
        print(f"Error: config file {path!r} ({source}) {what}", file=sys.stderr)
        sys.exit(1)
    try:
        return ApyroboConfig.from_file(path)
    except (yaml.YAMLError, ValueError, ImportError, OSError) as exc:
        detail = " ".join(str(exc).split())
        print(f"Error: could not read config file {path!r}: {detail}", file=sys.stderr)
        sys.exit(1)


# ---------------------------------------------------------------------------
# Package management commands
# ---------------------------------------------------------------------------

def _get_registry(args: argparse.Namespace) -> SkillRegistry:
    """Get or create a SkillRegistry, respecting --registry-dir."""
    registry_dir = getattr(args, "registry_dir", None)
    return SkillRegistry(registry_dir)


def cmd_pkg_init(args: argparse.Namespace) -> None:
    """Initialise a new skill package in a directory."""
    pkg = SkillPackage.init(
        name=args.name,
        version=args.version or "0.1.0",
        description=args.description or "",
        author=args.author or "",
        directory=args.directory or f"./{args.name}",
    )
    out_dir = args.directory or f"./{args.name}"
    print(f"Initialised package: {pkg.name}@{pkg.version}")
    print(f"  Directory: {out_dir}")
    print(f"  Manifest:  {out_dir}/skill-package.json")
    print(f"  Skills:    {out_dir}/skills/")
    print()
    print("Next steps:")
    print(f"  1. Add one JSON file per skill to {out_dir}/skills/, named <skill_id>.json")
    print(
        "     (start from a built-in: apyrobo skills --export navigate_to"
        f" > {out_dir}/skills/navigate_to.json)"
    )
    print(f"  2. List their ids in {out_dir}/skill-package.json under \"skills\"")
    print(f"  3. Check it: apyrobo pkg validate {out_dir}")
    print(f"  4. Run: apyrobo pkg pack {out_dir}")


def cmd_pkg_pack(args: argparse.Namespace) -> None:
    """Pack a package directory into a .skillpkg archive."""
    pkg = SkillPackage.load(args.directory)
    errors = pkg.validate()
    if errors:
        print(f"Validation errors in {args.directory}:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)

    output = args.output  # may be None
    archive_path = pkg.pack(args.directory, output)
    print(f"Packed: {pkg.name}@{pkg.version}")
    print(f"  Skills: {', '.join(pkg.skill_ids)}")
    print(f"  Archive: {archive_path}")


def cmd_pkg_install(args: argparse.Namespace) -> None:
    """Install a skill package from an archive or directory."""
    source = Path(args.source)
    if (
        source.is_dir()
        and not (source / "skill-package.json").exists()
        and (source / "pyproject.toml").exists()
    ):
        # apyrobo init makes a pip package, not a skill-package.json one.
        print(
            f"Install failed: {args.source} is a Python package (pyproject.toml), "
            "like the ones apyrobo init makes, not a skill-package.json package.\n"
            f"Install it with pip instead: pip install -e {args.source}\n"
            "Then apyrobo skills lists it under 'Installed skill packages'."
        )
        sys.exit(1)
    registry = _get_registry(args)
    try:
        pkg = registry.install(args.source, force=args.force)
        print(f"Installed: {pkg.name}@{pkg.version}")
        print(f"  Skills: {', '.join(pkg.skill_ids)}")

        unmet = registry.check_dependencies(pkg)
        if unmet:
            print()
            print("Unmet dependencies:")
            for dep in unmet:
                print(f"  - {dep}")
    except PackageConflict as e:
        print(f"Conflict: {e}")
        print("Use --force to overwrite.")
        sys.exit(1)
    except Exception as e:
        print(f"Install failed: {e}")
        sys.exit(1)


def cmd_pkg_remove(args: argparse.Namespace) -> None:
    """Remove an installed skill package."""
    registry = _get_registry(args)
    if registry.remove(args.name):
        print(f"Removed: {args.name}")
    else:
        print(f"Package not installed: {args.name}")
        sys.exit(1)


def cmd_pkg_list(args: argparse.Namespace) -> None:
    """List installed skill packages."""
    registry = _get_registry(args)
    packages = registry.list_packages()

    if not packages:
        print("No packages installed.")
        print("Install with: apyrobo pkg install <path>")
        print(
            "Python packages made by apyrobo init are installed with pip and "
            "listed by apyrobo skills, not here."
        )
        return

    for pkg_info in packages:
        name = pkg_info["name"]
        version = pkg_info.get("version", "?")
        desc = pkg_info.get("description", "")
        skills = pkg_info.get("skills", [])
        print(f"  {name}@{version}  ({_count(len(skills), 'skill')})")
        if desc:
            print(f"    {desc}")
        if args.verbose_list:
            print(f"    Skills: {', '.join(skills)}")
            tags = pkg_info.get("tags", [])
            if tags:
                print(f"    Tags: {', '.join(tags)}")
            deps = pkg_info.get("dependencies", {})
            if deps:
                dep_strs = [f"{k} {v}" for k, v in deps.items()]
                print(f"    Dependencies: {', '.join(dep_strs)}")


def cmd_pkg_info(args: argparse.Namespace) -> None:
    """Show detailed info about an installed package."""
    registry = _get_registry(args)
    pkg = registry.get(args.name)
    if pkg is None:
        print(f"Package not installed: {args.name}")
        sys.exit(1)

    print(f"Package: {pkg.name}")
    print(f"  Version:      {pkg.version}")
    print(f"  Description:  {pkg.description or '(none)'}")
    print(f"  Author:       {pkg.author or '(none)'}")
    print(f"  License:      {pkg.license}")
    print(f"  Homepage:     {pkg.homepage or '(none)'}")
    print(f"  Capabilities: {', '.join(pkg.required_capabilities) or '(none)'}")
    print(f"  Min APYROBO:  {pkg.min_apyrobo_version}")
    print(f"  Tags:         {', '.join(pkg.tags) or '(none)'}")
    print()
    print(f"Skills ({len(pkg.skills)}):")
    for skill in pkg.skills:
        print(f"  - {skill.skill_id}: {skill.name}")
        if skill.description:
            print(f"    {skill.description}")
    if pkg.dependencies:
        print()
        print("Dependencies:")
        for dep_name, constraint in pkg.dependencies.items():
            installed = registry.is_installed(dep_name)
            status = "installed" if installed else "MISSING"
            print(f"  - {dep_name} {constraint} ({status})")


def cmd_pkg_search(args: argparse.Namespace) -> None:
    """Search installed packages."""
    registry = _get_registry(args)
    results = registry.search(args.query)
    if not results:
        print(f"No packages match: {args.query!r}")
        return

    print(f"Results for {args.query!r}:")
    for r in results:
        name = r["name"]
        version = r.get("version", "?")
        desc = r.get("description", "")
        print(f"  {name}@{version}")
        if desc:
            print(f"    {desc}")


def cmd_pkg_validate(args: argparse.Namespace) -> None:
    """Validate a skill package directory."""
    try:
        pkg = SkillPackage.load(args.directory)
    except Exception as e:
        print(f"Failed to load package from {args.directory}: {e}")
        sys.exit(1)

    errors = pkg.validate()
    if errors:
        print(f"Package {pkg.name}@{pkg.version} has errors:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)

    print(f"Package {pkg.name}@{pkg.version} is valid.")
    print(f"  Skills: {', '.join(pkg.skill_ids)}")
    print(f"  Dependencies: {len(pkg.dependencies)}")
    print(f"  Tags: {', '.join(pkg.tags) or '(none)'}")


# ---------------------------------------------------------------------------
# apyrobo connect — one-command connection test
# ---------------------------------------------------------------------------

def _connect_with_timeout(uri: str, timeout: float) -> tuple[Any, float, str | None]:
    """Run Robot.discover + robot.connect in a background thread with a wall-clock timeout.

    Returns (robot, elapsed_s, error_message).
    On success: (robot, elapsed_s, None).
    On failure: (None,  elapsed_s, "<reason>").
    """
    robot_box: list[Any] = [None]
    elapsed_box: list[float] = [timeout]
    error_box: list[str | None] = [None]

    def _attempt() -> None:
        t0 = time.monotonic()
        try:
            r = Robot.discover(uri)
            r.connect()
            robot_box[0] = r
        except Exception as exc:
            error_box[0] = str(exc)
        finally:
            elapsed_box[0] = time.monotonic() - t0

    thread = threading.Thread(target=_attempt, daemon=True)
    thread.start()
    thread.join(timeout=timeout)

    if thread.is_alive():
        return None, timeout, f"Connection timed out after {timeout:.0f}s"
    return robot_box[0], elapsed_box[0], error_box[0]


def cmd_connect(args: argparse.Namespace) -> None:
    """Connect to a robot and optionally run a verification suite."""
    uri: str = args.uri
    timeout: float = getattr(args, "timeout", 10.0)
    as_json: bool = getattr(args, "json", False)
    verify: bool = getattr(args, "verify", False)

    if not as_json:
        print(f"Connecting to {uri}...")

    robot, connect_time, error = _connect_with_timeout(uri, timeout)

    if error:
        if as_json:
            print(json.dumps({
                "uri": uri,
                "connected": False,
                "error": error,
                "connect_time_s": round(connect_time, 3),
            }))
        else:
            print(f"{_icon('fail')} {error}")
        sys.exit(1)

    if not as_json:
        print(f"{_icon('pass')} Connected in {connect_time:.1f}s")

    # Auto-discovery: detect hardware spec from live ROS nodes (best-effort)
    detected_hw: dict[str, Any] = {}
    try:
        from apyrobo.hardware import HardwareRegistry, AutoDiscovery
        _hw_reg = HardwareRegistry()
        _disc = AutoDiscovery(_hw_reg)
        _hw_spec = _disc.detect()
        if _hw_spec:
            detected_hw = {
                "robot_id": _hw_spec.robot_id,
                "model": _hw_spec.model,
                "skill_package": _hw_spec.skill_package,
            }
            if not as_json:
                print(f"  Hardware: {_disc.summary(_hw_spec)}")
            _disc.load_skill_package(_hw_spec)
    except Exception:
        pass

    if not verify:
        if as_json:
            payload: dict[str, Any] = {
                "uri": uri,
                "connected": True,
                "connect_time_s": round(connect_time, 3),
            }
            if detected_hw:
                payload["hardware"] = detected_hw
            print(json.dumps(payload))
        return

    # --verify: run the full check suite
    checks: list[dict[str, Any]] = []

    if not as_json:
        print()
        print(f"apyrobo connect --verify {uri}")
        print(_RULE)

    # 1. Position
    try:
        pos = robot.get_position()
        checks.append({"name": "position", "status": "pass", "value": list(pos)})
        if not as_json:
            print(f"{_icon('pass')} {'Position':<14} ({pos[0]:.2f}, {pos[1]:.2f})")
    except Exception as exc:
        checks.append({"name": "position", "status": "fail", "value": None, "error": str(exc)})
        if not as_json:
            print(f"{_icon('fail')} {'Position':<14} failed: {exc}")

    # 2. Battery
    try:
        health_data = robot.get_health()
        battery = health_data.get("battery_pct")
        if battery is not None:
            status = "warn" if battery < 20 else "pass"
            checks.append({"name": "battery", "status": status, "value": round(float(battery), 1)})
            if not as_json:
                print(f"{_icon(status)} {'Battery':<14} {battery:.0f}%")
        else:
            checks.append({"name": "battery", "status": "warn", "value": None})
            if not as_json:
                print(f"{_icon('warn')} {'Battery':<14} not available")
    except Exception:
        checks.append({"name": "battery", "status": "warn", "value": None})
        if not as_json:
            print(f"{_icon('warn')} {'Battery':<14} not available")

    # 3. Capabilities / Skills
    try:
        caps = robot.capabilities()
        cap_list = caps.capabilities
        names = [c.name for c in cap_list]
        count = len(names)
        display = ", ".join(names[:3])
        if count > 3:
            display += f", +{count - 3} more"
        checks.append({"name": "capabilities", "status": "pass", "value": names})
        if not as_json:
            print(f"{_icon('pass')} {'Capabilities':<14} {display}  ({_count(count, 'skill')})")
    except Exception as exc:
        checks.append({"name": "capabilities", "status": "fail", "value": None, "error": str(exc)})
        if not as_json:
            print(f"{_icon('fail')} {'Capabilities':<14} failed: {exc}")

    # 4. Round-trip latency — p50 of 3 calls
    try:
        raw: list[float] = []
        for _ in range(3):
            t = time.monotonic()
            robot.get_position()
            raw.append(time.monotonic() - t)
        raw.sort()
        p50_ms = raw[len(raw) // 2] * 1000
        checks.append({"name": "latency_ms_p50", "status": "pass", "value": round(p50_ms, 1)})
        if not as_json:
            print(f"{_icon('pass')} {'Latency':<14} {p50_ms:.0f}ms p50")
    except Exception as exc:
        checks.append({"name": "latency_ms_p50", "status": "fail", "value": None, "error": str(exc)})
        if not as_json:
            print(f"{_icon('fail')} {'Latency':<14} failed: {exc}")

    # 5. Health monitor — wait 2 s then sample is_healthy (ros2:// only)
    health_monitor = robot.health
    if health_monitor is not None:
        time.sleep(2)
        is_healthy = health_monitor.is_healthy
        status = "pass" if is_healthy else "warn"
        label = "online" if is_healthy else "no odom received"
        checks.append({"name": "health_monitor", "status": status, "value": is_healthy})
        if not as_json:
            print(f"{_icon(status)} {'Health':<14} {label}")
    else:
        checks.append({"name": "health_monitor", "status": "pass", "value": None, "note": "not applicable"})
        if not as_json:
            print(f"{_icon('pass')} {'Health':<14} not monitored")

    if not as_json:
        print(_RULE)

    passed = sum(1 for c in checks if c["status"] == "pass")
    warnings = sum(1 for c in checks if c["status"] == "warn")
    failures = sum(1 for c in checks if c["status"] == "fail")

    if as_json:
        print(json.dumps({
            "uri": uri,
            "connected": True,
            "connect_time_s": round(connect_time, 3),
            "checks": checks,
            "summary": {"passed": passed, "warnings": warnings, "failures": failures},
        }, indent=2))
    else:
        print(f"{_count(passed, 'check')} passed · {_count(warnings, 'warning')} · "
              f"{_count(failures, 'failure')}")

    if failures > 0:
        sys.exit(1)


# ---------------------------------------------------------------------------
# apyrobo doctor — environment diagnostics
# ---------------------------------------------------------------------------

_RULE = "─" * 38
_LLM_KEYS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY")


@dataclass
class _CheckResult:
    status: str        # "pass" | "warn" | "fail"
    message: str       # single-line detail shown next to the icon
    hint: str | None = None  # fix hint, indented below on warn/fail
    name: str = "check"      # stable id for JSON reports (apyrobo diagnose)


def _icon(status: str) -> str:
    return {"pass": "✅ ", "warn": "⚠️ ", "fail": "❌ "}.get(status, "   ")


def _check_python_version() -> _CheckResult:
    vi = sys.version_info
    vs = f"{vi[0]}.{vi[1]}.{vi[2]}"
    if (vi[0], vi[1]) >= (3, 10):
        return _CheckResult("pass", f"Python {vs}")
    return _CheckResult(
        "fail", f"Python {vs} (3.10+ required)",
        hint="Upgrade Python: https://www.python.org/downloads/",
    )


def _check_apyrobo_install() -> _CheckResult:
    try:
        import apyrobo  # noqa: PLC0415
        return _CheckResult("pass", f"apyrobo {apyrobo.__version__}")
    except Exception as exc:
        return _CheckResult(
            "fail", f"apyrobo not importable: {exc}",
            hint="pip install apyrobo",
        )


def _check_rclpy() -> tuple[_CheckResult, bool]:
    """Returns (result, rclpy_available)."""
    try:
        import rclpy  # noqa: F401, PLC0415
        return _CheckResult("pass", "rclpy available"), True
    except ImportError:
        return _CheckResult(
            "warn", "rclpy not found",
            hint=(
                "ros2:// needs ROS 2's Python. Source ROS 2 "
                "(source /opt/ros/<distro>/setup.bash) and run APYROBO with "
                "that Python, on the robot or on a machine on its "
                "ROS_DOMAIN_ID; the apyrobo-api Docker image has no ROS 2. "
                "See docs/first-real-robot.md. "
                "Then test: apyrobo connect --verify ros2://<robot>"
            ),
        ), False


def _check_ros_domain_id() -> _CheckResult:
    domain_id = os.environ.get("ROS_DOMAIN_ID")
    if domain_id:
        return _CheckResult("pass", f"ROS_DOMAIN_ID={domain_id}")
    return _CheckResult(
        "warn", "ROS_DOMAIN_ID not set (defaults to 0, may clash)",
        hint="export ROS_DOMAIN_ID=42  (any unique integer per ROS network)",
    )


def _check_mock_adapter() -> _CheckResult:
    try:
        t0 = time.monotonic()
        Robot.discover("mock://test")
        elapsed = time.monotonic() - t0
        if elapsed < 1.0:
            return _CheckResult("pass", "Mock adapter ok")
        return _CheckResult("warn", f"Mock adapter slow ({elapsed:.2f}s)")
    except Exception as exc:
        return _CheckResult(
            "fail", f"Mock adapter failed: {exc}",
            hint="Reinstall apyrobo: pip install --force-reinstall apyrobo",
        )


def _litellm_installed() -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec("litellm") is not None
    except (ImportError, ValueError):
        return False


_LLM_EXTRA_HINT = "pip install 'apyrobo[llm]'"


def _check_llm_api_key() -> _CheckResult:
    # The LLM agent needs both a key and litellm (the apyrobo[llm] extra).
    # A key alone used to pass here while every LLM plan fell back to the
    # rule planner with "litellm is required".
    found = [k for k in _LLM_KEYS if os.environ.get(k)]
    has_litellm = _litellm_installed()
    if found and has_litellm:
        return _CheckResult("pass", f"LLM API key present ({found[0]})")
    if found:
        return _CheckResult(
            "warn",
            f"LLM API key present ({found[0]}), but litellm is not installed",
            hint=(
                f"Install it with: {_LLM_EXTRA_HINT}. Without it, --provider llm "
                "and LLM profiles fall back to the rule planner"
            ),
        )
    hint = "Set one to use the LLM agent"
    if not has_litellm:
        hint += f", and install litellm with: {_LLM_EXTRA_HINT}"
    return _CheckResult(
        "warn",
        f"No LLM API key found ({', '.join(_LLM_KEYS)})",
        hint=hint,
    )


#: What Docker is for, said in every Docker warning: a new user on mock:// or a
#: robot with ROS 2 does not need it.
_DOCKER_USE = (
    "Optional: only the simulated Nav2-in-Gazebo setup (docs/QUICKSTART.md) needs "
    "Docker; apyrobo mcp on mock:// and ros2:// on a robot do not."
)


def _first_line(data: bytes | str | None) -> str:
    if not data:
        return ""
    text = data.decode(errors="replace") if isinstance(data, bytes) else data
    for line in text.splitlines():
        if line.strip():
            return line.strip()[:200]
    return ""


def _check_docker() -> _CheckResult:
    try:
        proc = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            timeout=3,
        )
    except FileNotFoundError:
        return _CheckResult("warn", "Docker not found", hint=_DOCKER_USE)
    except subprocess.TimeoutExpired:
        return _CheckResult(
            "warn", "Docker did not answer within 3 s",
            hint="'docker info' timed out: the Docker daemon may still be starting. "
            + _DOCKER_USE,
        )
    if proc.returncode == 0:
        return _CheckResult("pass", "Docker available")
    reason = _first_line(proc.stderr) or f"exit code {proc.returncode}"
    return _CheckResult(
        "warn", "Docker is installed but not responding",
        hint=f"'docker info' failed ({reason}). Start the Docker daemon or Docker "
        "Desktop, or give your user access to it. " + _DOCKER_USE,
    )


def _registry_server_installed() -> bool:
    """True if the packages that ``apyrobo registry start`` needs are here.

    uvicorn alone is not enough: the MCP SDK installs it without fastapi.
    """
    import importlib.util

    try:
        return all(importlib.util.find_spec(name) for name in ("uvicorn", "fastapi"))
    except (ImportError, ValueError):
        return False


def _check_skill_registry() -> _CheckResult:
    try:
        urllib.request.urlopen("http://localhost:8080/health", timeout=2)
        return _CheckResult("pass", "Skill registry reachable at localhost:8080")
    except Exception:
        start = "apyrobo registry start"
        if not _registry_server_installed():
            start = "pip install 'apyrobo[registry]', then " + start
        return _CheckResult(
            "warn", "Skill registry not reachable at localhost:8080",
            hint="Optional: only apyrobo registry search/install/publish and apyrobo "
            f"skill search/publish need one. To run one here: {start}",
        )


def run_doctor_checks() -> list[_CheckResult]:
    """Run all environment checks. Exposed for testing."""
    import dataclasses

    def named(result: _CheckResult, name: str) -> _CheckResult:
        return dataclasses.replace(result, name=name)

    results: list[_CheckResult] = []
    results.append(named(_check_python_version(), "python"))
    results.append(named(_check_apyrobo_install(), "apyrobo"))
    rclpy_result, rclpy_ok = _check_rclpy()
    results.append(named(rclpy_result, "rclpy"))
    if rclpy_ok:
        results.append(named(_check_ros_domain_id(), "ros_domain_id"))
    results.append(named(_check_mock_adapter(), "mock_adapter"))
    results.append(named(_check_llm_api_key(), "llm"))
    results.append(named(_check_docker(), "docker"))
    results.append(named(_check_skill_registry(), "skill_registry"))
    return results


def cmd_doctor(args: argparse.Namespace) -> None:
    """Run environment diagnostics (also aliased as `apyrobo diagnose`)."""
    print("apyrobo doctor")
    print(_RULE)

    results = run_doctor_checks()

    for result in results:
        print(f"{_icon(result.status)} {result.message}")
        if result.hint and result.status != "pass":
            print(f"    → {result.hint}")

    passed = sum(1 for r in results if r.status == "pass")
    warnings = sum(1 for r in results if r.status == "warn")
    failures = sum(1 for r in results if r.status == "fail")

    print(_RULE)
    print(f"{passed} passed · {_count(warnings, 'warning')} · {_count(failures, 'failure')}")

    if failures > 0:
        sys.exit(1)


# ---------------------------------------------------------------------------
# apyrobo diagnose --robot — full diagnostic report
# ---------------------------------------------------------------------------

class _LogCapture(logging.Handler):
    """Buffer the last N warning/error log records."""

    def __init__(self, maxlen: int = 20) -> None:
        super().__init__()
        self._records: list[dict[str, str]] = []
        self._maxlen = maxlen
        self.setLevel(logging.WARNING)

    def emit(self, record: logging.LogRecord) -> None:
        import datetime
        entry = {
            "level": record.levelname,
            "message": self.format(record),
            "logger": record.name,
            "timestamp": datetime.datetime.fromtimestamp(
                record.created, tz=datetime.timezone.utc
            ).isoformat(),
        }
        self._records.append(entry)
        if len(self._records) > self._maxlen:
            self._records.pop(0)

    def entries(self) -> list[dict[str, str]]:
        return list(self._records)


def _collect_system_info() -> dict[str, Any]:
    import platform
    vi = sys.version_info
    return {
        "python": f"{vi.major}.{vi.minor}.{vi.micro}",
        "os": platform.platform(),
        "ros_domain_id": os.environ.get("ROS_DOMAIN_ID", "0"),
    }


def _collect_health_info(robot: Any) -> dict[str, Any]:
    """Read ConnectionHealth state if available."""
    health_mon = getattr(robot, "health", None)
    if health_mon is None:
        return {"available": False}
    try:
        result: dict[str, Any] = {"available": True, "is_healthy": health_mon.is_healthy}
        # last_odom_age_s: compute from internal timestamp if exposed
        last_odom = getattr(health_mon, "_last_odom_time", None)
        if last_odom is not None:
            result["last_odom_age_s"] = round(time.monotonic() - last_odom, 3)
        reconnect = getattr(health_mon, "_reconnect_count", None)
        if reconnect is not None:
            result["reconnect_count"] = reconnect
        return result
    except Exception as exc:
        return {"available": True, "error": str(exc)}


def _collect_recent_tasks(limit: int = 10) -> list[dict[str, Any]]:
    """Query EpisodicStore for recent task history; returns [] on any failure."""
    try:
        from apyrobo.memory.episodic import EpisodicStore
        store = EpisodicStore()
        episodes = store.query(limit=limit, order="DESC")
        return [
            {
                "task": ep.task,
                "robot_id": ep.robot_id,
                "outcome": ep.outcome,
                "duration_s": ep.duration_s,
                "timestamp": ep.timestamp,
                "skills_run": ep.skills_run,
            }
            for ep in episodes
        ]
    except Exception:
        return []


def _run_robot_checks(robot: Any, uri: str) -> list[dict[str, Any]]:
    """Run the same checks as `connect --verify` and return them as dicts."""
    checks: list[dict[str, Any]] = []

    # Position
    try:
        pos = robot.get_position()
        checks.append({"name": "position", "status": "pass", "value": list(pos)})
    except Exception as exc:
        checks.append({"name": "position", "status": "fail", "value": None, "error": str(exc)})

    # Battery
    try:
        health_data = robot.get_health()
        battery = health_data.get("battery_pct")
        if battery is not None:
            status = "warn" if battery < 20 else "pass"
            checks.append({"name": "battery", "status": status, "value": round(float(battery), 1)})
        else:
            checks.append({"name": "battery", "status": "warn", "value": None})
    except Exception:
        checks.append({"name": "battery", "status": "warn", "value": None})

    # Capabilities
    try:
        caps = robot.capabilities()
        names = [c.name for c in caps.capabilities]
        checks.append({"name": "capabilities", "status": "pass", "value": names})
    except Exception as exc:
        checks.append({"name": "capabilities", "status": "fail", "value": None, "error": str(exc)})

    # Latency p50
    try:
        raw: list[float] = []
        for _ in range(3):
            t = time.monotonic()
            robot.get_position()
            raw.append(time.monotonic() - t)
        raw.sort()
        p50_ms = raw[len(raw) // 2] * 1000
        checks.append({"name": "latency_ms_p50", "status": "pass", "value": round(p50_ms, 1)})
    except Exception as exc:
        checks.append({"name": "latency_ms_p50", "status": "fail", "value": None, "error": str(exc)})

    return checks


def cmd_diagnose(args: argparse.Namespace) -> None:
    """Extended diagnostics with optional robot connection and JSON export."""
    import datetime

    uri: str | None = getattr(args, "robot", None)
    out: str | None = getattr(args, "out", None)
    timeout: float = getattr(args, "timeout", 10.0)

    # Install log capture early so we catch warnings during robot connect
    log_capture = _LogCapture(maxlen=20)
    root_logger = logging.getLogger()
    root_logger.addHandler(log_capture)

    report: dict[str, Any] = {
        "generated_at": datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
        "apyrobo_version": _get_apyrobo_version(),
        "system": _collect_system_info(),
        "robot": None,
        "health": None,
        "recent_tasks": [],
        "log_entries": [],
        "checks": [],
    }

    # Always run environment doctor checks
    doctor_results = run_doctor_checks()
    report["checks"] = []
    for r in doctor_results:
        check: dict[str, Any] = {"name": r.name, "status": r.status, "message": r.message}
        if r.hint and r.status != "pass":
            check["hint"] = r.hint
        report["checks"].append(check)

    if uri:
        robot, connect_time, error = _connect_with_timeout(uri, timeout)

        if error or robot is None:
            report["robot"] = {
                "uri": uri,
                "connected": False,
                "connect_time_s": round(connect_time, 3),
                "error": error or "unknown",
            }
            print(
                f"Could not connect to {uri}: {error or 'unknown error'} "
                "(recorded in the report)",
                file=sys.stderr,
            )
        else:
            # Basic adapter state
            robot_info: dict[str, Any] = {
                "uri": uri,
                "connected": True,
                "connect_time_s": round(connect_time, 3),
            }
            try:
                pos = robot.get_position()
                robot_info["position"] = list(pos)
            except Exception:
                robot_info["position"] = None

            try:
                h = robot.get_health()
                robot_info["battery_pct"] = h.get("battery_pct")
            except Exception:
                robot_info["battery_pct"] = None

            report["robot"] = robot_info
            report["health"] = _collect_health_info(robot)
            report["checks"].extend(_run_robot_checks(robot, uri))

        report["recent_tasks"] = _collect_recent_tasks(limit=10)

    # Attach buffered log entries after everything has run
    report["log_entries"] = log_capture.entries()
    root_logger.removeHandler(log_capture)

    payload = json.dumps(report, indent=2, default=str)

    if out == "-" or (not out and uri is None and not sys.stdout.isatty()):
        # --out - : write JSON to stdout
        print(payload)
    elif out == "-":
        print(payload)
    elif out:
        with open(out, "w") as f:
            f.write(payload)
        print(f"Diagnostic report written to {out}")
    else:
        # Default: write to timestamped file
        import datetime as _dt
        ts = _dt.datetime.now().strftime("%Y%m%dT%H%M%S")
        default_out = f"apyrobo-diag-{ts}.json"
        with open(default_out, "w") as f:
            f.write(payload)
        print(f"Diagnostic report written to {default_out}")


def _get_apyrobo_version() -> str:
    try:
        import apyrobo
        return apyrobo.__version__
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# apyrobo test-skill — isolated skill test runner
# ---------------------------------------------------------------------------

def _load_skill_entry_points() -> list[str]:
    """Load every installed ``apyrobo.skills`` entry point.

    Each entry point names a package's ``register`` function (the layout
    ``apyrobo init <name>`` scaffolds); it is called so the package's @skill
    functions land in the skill registries. A loaded object that is not
    callable counts as loaded by its import alone. Failures are reported on
    stderr and skipped. Returns the names of the entry points that loaded.
    """
    from importlib.metadata import entry_points

    loaded: list[str] = []
    for ep in entry_points(group="apyrobo.skills"):
        try:
            obj = ep.load()
            if callable(obj):
                obj()
        except Exception as exc:  # noqa: BLE001 - one broken package must not stop the rest
            print(f"Warning: skill package entry point {ep.name!r} failed to load: {exc}",
                  file=sys.stderr)
            continue
        loaded.append(ep.name)
    return loaded


def cmd_test_skill(args: argparse.Namespace) -> None:
    """Run a skill against a mock robot and report results."""
    skill_id_or_file: str = args.skill
    robot_uri: str = getattr(args, "robot", "mock://test")
    params_json: str | None = getattr(args, "params", None)
    repeat: int = getattr(args, "repeat", 1)

    # Parse params
    params: dict[str, Any] = {}
    if params_json:
        try:
            params = json.loads(params_json)
        except json.JSONDecodeError as exc:
            print(f"Error: --params is not valid JSON: {exc}", file=sys.stderr)
            sys.exit(1)
        if not isinstance(params, dict):
            kind = {list: "an array", str: "a string", bool: "true/false",
                    type(None): "null"}.get(type(params), "a number")
            print(f"Error: --params must be a JSON object of parameter names, got "
                  f"{kind}: {params_json}; e.g. "
                  "--params '{\"x\": 1, \"y\": 2}'", file=sys.stderr)
            sys.exit(1)
    if repeat < 1:
        print(f"Error: --repeat must be 1 or more, got {repeat}", file=sys.stderr)
        sys.exit(1)

    # Determine if skill_id_or_file is a file path
    from pathlib import Path as _Path
    skill_file = _Path(skill_id_or_file)
    skill_id = skill_id_or_file

    from apyrobo.skills.handlers import _DEFAULT_REGISTRY, dispatch as _dispatch
    from apyrobo.skills.skill import BUILTIN_SKILLS
    from apyrobo.skills.decorators import get_decorated_skills

    if skill_file.suffix == ".py" and skill_file.exists():
        # Import the file so @skill decorators run
        import importlib.util
        spec = importlib.util.spec_from_file_location("_test_skill_mod", skill_file)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
        # The skill named after the file, else the file's only @skill
        skill_id = skill_file.stem
        if skill_id not in get_decorated_skills():
            in_file = sorted(
                sid for sid, (_s, fn) in get_decorated_skills().items()
                if getattr(fn, "__module__", None) == "_test_skill_mod"
            )
            if len(in_file) == 1:
                skill_id = in_file[0]
            elif len(in_file) > 1:
                print(f"Error: {skill_file} defines {len(in_file)} skills "
                      f"({', '.join(in_file)}) and none is named {skill_id!r}.",
                      file=sys.stderr)
                print("Hint: name the file after the skill to run, or pass the skill ID "
                      "of an installed package.", file=sys.stderr)
                sys.exit(1)

    # Resolve the handler — check global registry first, then decorated skills,
    # then installed skill packages (the apyrobo.skills entry point group)
    handler = _DEFAULT_REGISTRY.resolve(skill_id)
    if handler is None and skill_id not in get_decorated_skills():
        _load_skill_entry_points()
        handler = _DEFAULT_REGISTRY.resolve(skill_id)
    if handler is None:
        # Try decorated skills (file may have registered via @skill)
        dec = get_decorated_skills()
        if skill_id in dec:
            _skill_def, fn = dec[skill_id]
            import inspect as _inspect
            accepted = set(_inspect.signature(fn).parameters)

            def handler(robot: Any, p: dict) -> bool:  # type: ignore[misc]
                filtered = {k: v for k, v in p.items() if k in accepted}
                if "robot" in accepted:
                    filtered["robot"] = robot
                result = fn(**filtered)
                return bool(result) if result is not None else True
        else:
            print(f"Error: skill {skill_id!r} not found in handler registry, @skill registry "
                  "or installed skill packages.", file=sys.stderr)
            known = sorted(set(_DEFAULT_REGISTRY.skill_ids()) | set(get_decorated_skills()))
            print(f"Known skill IDs: {', '.join(known) or '(none)'}. "
                  "Run 'apyrobo skills' for the built-in and installed ones.", file=sys.stderr)
            print("Hint: register it with @skill_handler or @skill, or install a package "
                  "that declares an apyrobo.skills entry point.", file=sys.stderr)
            sys.exit(1)

    # Build the Skill metadata (for precondition check display)
    skill_meta = BUILTIN_SKILLS.get(skill_id)
    if skill_meta is None:
        dec = get_decorated_skills()
        if skill_id in dec:
            skill_meta = dec[skill_id][0]

    # Connect to robot
    try:
        robot = Robot.discover(robot_uri)
    except Exception as exc:
        print(f"Error: could not connect to {robot_uri!r}: {exc}", file=sys.stderr)
        sys.exit(1)

    # Safety: the skill drives the robot through the enforcer, so --robot can
    # name a real robot without bypassing the speed limit or no-go zones.
    enforced = robot if isinstance(robot, SafetyEnforcer) else SafetyEnforcer(robot)

    # Merge default params from skill metadata with user-supplied params
    merged_params: dict[str, Any] = {}
    if skill_meta is not None:
        merged_params.update(skill_meta.parameters)
    merged_params.update(params)

    _W = 50
    print("─" * _W)
    print(f"Skill:    {skill_id}")
    print(f"Robot:    {robot_uri}")
    print(f"Runs:     {repeat}")

    # Capability mismatch check — emit structured warning before running
    if skill_meta is not None:
        from apyrobo.core.schemas import CapabilityType
        required_cap: Any = getattr(skill_meta, "required_capability", None)
        if required_cap is not None and required_cap != CapabilityType.CUSTOM:
            try:
                caps = robot.capabilities()
                robot_cap_types = {c.capability_type for c in caps.capabilities}
                if required_cap not in robot_cap_types:
                    _CAP_PACKAGES = {
                        CapabilityType.MANIPULATE: "apyrobo-skills-ur / apyrobo-skills-franka",
                        CapabilityType.PICK:       "apyrobo-skills-ur / apyrobo-skills-franka",
                        CapabilityType.PLACE:      "apyrobo-skills-ur / apyrobo-skills-franka",
                        CapabilityType.NAVIGATE:   "apyrobo-skills-turtlebot4 / apyrobo-skills-spot",
                        CapabilityType.DOCK:       "apyrobo-skills-turtlebot4",
                    }
                    print()
                    print("  ⚠  Capability mismatch detected:")
                    print(f"       Skill requires: {required_cap.value!r}")
                    print(f"       Robot provides: {[c.capability_type.value for c in caps.capabilities]}")
                    hint = _CAP_PACKAGES.get(required_cap)
                    if hint:
                        print(f"       Fix:            pip install {hint}")
                    print("  (skill may still run if the robot handles the call gracefully)")
            except Exception:
                pass

    print()

    times: list[float] = []
    passed = 0
    failures: list[str] = []

    for i in range(1, repeat + 1):
        t0 = time.monotonic()
        exc_info: str | None = None
        retval: Any = None
        try:
            retval = handler(enforced, merged_params)
            ok = bool(retval) if retval is not None else True
        except Exception as exc:
            ok = False
            exc_info = str(exc)

        elapsed = time.monotonic() - t0
        times.append(elapsed)
        if ok:
            passed += 1
        else:
            failures.append(exc_info or f"returned {retval!r}")

        icon = "✅" if ok else "❌"
        detail = f"{retval}" if exc_info is None else f"raised: {exc_info}"
        print(f"  Run {i}  {icon}  {elapsed:.3f}s   {detail}")

    print()
    avg = sum(times) / len(times) if times else 0.0
    min_t = min(times) if times else 0.0
    max_t = max(times) if times else 0.0
    print(f"Passed: {passed}/{repeat}   Avg: {avg:.3f}s   Min: {min_t:.3f}s   Max: {max_t:.3f}s")
    print("─" * _W)

    if passed < repeat:
        # Structured failure summary with fix hints
        print()
        print("  Failure summary:")
        for msg in set(failures):
            print(f"    • {msg}")
            # Surface common fix hints
            if "AttributeError" in (msg or "") and "gripper" in (msg or "").lower():
                print("      Fix: robot does not support gripper — check robot capabilities")
            elif "TimeoutError" in (msg or "") or "timeout" in (msg or "").lower():
                print("      Fix: increase --timeout or check robot connection")
            elif "CapabilityError" in (msg or "") or "capability" in (msg or "").lower():
                print("      Fix: install the matching skill package for this robot type")
        sys.exit(1)


# ---------------------------------------------------------------------------
# apyrobo registry start — launch the FastAPI skill registry
# ---------------------------------------------------------------------------

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _warn_open_host(host: str, port: int, what: str) -> None:
    """Warn that an unauthenticated HTTP server is reachable from other machines."""
    print(
        f"warning: --host {host} accepts connections from other machines, and "
        f"this server has no login: anyone who can reach port {port} can {what}. "
        f"Use the default --host 127.0.0.1 unless you need other machines to "
        f"connect.",
        file=sys.stderr, flush=True,
    )


def cmd_registry_start(args: argparse.Namespace) -> None:
    """Start the APYROBO skill registry server using uvicorn."""
    port: int = getattr(args, "port", 8080)
    db_path: str | None = getattr(args, "db", None)
    host: str = getattr(args, "host", "127.0.0.1")

    try:
        import uvicorn  # type: ignore[import]
    except ImportError:
        print(
            "Error: uvicorn is required to start the registry server.\n"
            "Install it with: pip install 'apyrobo[registry]'",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        from apyrobo.registry.server import create_app
        app = create_app(seed=getattr(args, "seed", False))
    except ImportError as exc:
        print(f"Error: could not load registry server: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Starting APYROBO skill registry on http://{host}:{port}")
    if host not in _LOOPBACK_HOSTS:
        _warn_open_host(
            host, port,
            "read listings, and publish them unless APYROBO_REGISTRY_TOKEN is set",
        )
    print("  Listings are kept in memory and lost when the server stops.")
    if db_path:
        print(f"  Note: --db {db_path} is ignored; nothing is written to disk.")
    print("  Press Ctrl+C to stop\n")
    uvicorn.run(app, host=host, port=port, log_level="info")


# ---------------------------------------------------------------------------
# apyrobo skill search / publish — remote registry client commands
# ---------------------------------------------------------------------------

def _registry_base_url(args: argparse.Namespace) -> str:
    return getattr(args, "registry", "http://localhost:8080").rstrip("/")


def cmd_skill_search(args: argparse.Namespace) -> None:
    """Search the remote skill registry."""
    query: str = args.query
    base = _registry_base_url(args)
    url = f"{base}/search?q={urllib.parse.quote(query)}"

    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            results = json.loads(resp.read().decode())
    except urllib.error.URLError as exc:
        print(
            f"Error: could not reach registry at {base}\n"
            f"  Reason: {exc}\n"
            "  Start the registry with: apyrobo registry start",
            file=sys.stderr,
        )
        sys.exit(1)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    if not results:
        print(f"No skills found matching {query!r}")
        return

    print(f"Found {len(results)} skill(s) matching {query!r}:\n")
    for pkg in results:
        name = pkg.get("name", "?")
        version = pkg.get("version", "?")
        description = pkg.get("description", "")
        tags = ", ".join(pkg.get("tags", [])) or "—"
        print(f"  {name}  v{version}")
        print(f"    {description}")
        print(f"    Tags: {tags}")
        print()


def cmd_skill_publish(args: argparse.Namespace) -> None:
    """Publish a skill package to the remote registry."""
    base = _registry_base_url(args)
    url = f"{base}/skills"

    name: str = args.name
    version: str = args.version
    description: str = args.description
    author: str = getattr(args, "author", "")
    download_url: str = args.download_url
    token: str = args.token

    # Generate a placeholder checksum so the model validator passes
    import hashlib
    checksum = hashlib.sha256(f"{name}-{version}".encode()).hexdigest()

    payload = json.dumps({
        "package": {
            "name": name,
            "version": version,
            "description": description,
            "author": author,
            "license": "Apache-2.0",
            "tags": [],
            "download_url": download_url,
            "checksum": checksum,
            "apyrobo_version_min": "1.0.0",
        },
        "token": token,
    }).encode()

    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            result = json.loads(resp.read().decode())
        print(f"Published: {result.get('name')} v{result.get('version')}")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode()
        print(f"Error: publish failed (HTTP {exc.code}): {body}", file=sys.stderr)
        sys.exit(1)
    except urllib.error.URLError as exc:
        print(
            f"Error: could not reach registry at {base}\n"
            f"  Reason: {exc}\n"
            "  Start the registry with: apyrobo registry start",
            file=sys.stderr,
        )
        sys.exit(1)


# ---------------------------------------------------------------------------
# apyrobo skill compose — interactive skill composition REPL
# ---------------------------------------------------------------------------

def cmd_skill_compose(args: argparse.Namespace) -> None:
    """Start the interactive skill composition REPL."""
    robot_uri: str = getattr(args, "robot", "mock://turtlebot4")
    library_arg: str | None = getattr(args, "library", None)

    robot = _discover_or_exit(robot_uri)

    # Build library
    from apyrobo.skills.library import SkillLibrary
    if library_arg:
        # Treat as a Python file path: import it so @skill decorators fire
        from pathlib import Path as _Path
        lib_path = _Path(library_arg)
        if lib_path.exists() and lib_path.suffix == ".py":
            import importlib.util
            spec = importlib.util.spec_from_file_location("_compose_lib", lib_path)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)  # type: ignore[union-attr]
        library = SkillLibrary.from_decorated()
    else:
        library = SkillLibrary.from_decorated()

    from apyrobo.skills.compose import ComposeREPL
    ComposeREPL(robot, library).run()


# Packages a voice adapter imports only when it starts listening, and how to
# install them. A bare `pip install apyrobo` has none of them.
_VOICE_INSTALL = {
    "whisper": "pip install openai-whisper sounddevice numpy",
    "openai": "pip install openai sounddevice numpy",
}
_VOICE_MODULES = {"numpy", "sounddevice", "whisper", "openai"}


def _voice_listen_failed(exc: Exception, adapter: str, command: str) -> None:
    """One error line and exit 1 when a voice adapter cannot listen here.

    Re-raises anything that is not a missing voice package, a missing PortAudio
    library, a microphone that cannot be opened, a failed OpenAI speech call
    or piper's speech-output-only refusal, so real bugs still show their
    traceback.
    """
    mock_hint = f"Or try it without a microphone: apyrobo {command} --adapter mock"
    from apyrobo.voice import OpenAIVoiceError
    if isinstance(exc, OpenAIVoiceError):
        print(f"Error: {exc}\n{mock_hint}", file=sys.stderr)
        sys.exit(1)
    if isinstance(exc, ImportError) and (exc.name or "").split(".")[0] in _VOICE_MODULES:
        install = _VOICE_INSTALL.get(adapter, f"pip install {exc.name}")
        print(
            f"Error: the {adapter} voice adapter needs packages that are not "
            f"installed ({exc}).\n"
            f"Install them with: {install}\n{mock_hint}",
            file=sys.stderr,
        )
        sys.exit(1)
    if isinstance(exc, NotImplementedError) and adapter == "piper":
        print(
            "Error: the piper adapter only speaks; it cannot listen.\n"
            "Use --adapter whisper or --adapter openai to listen.\n" + mock_hint,
            file=sys.stderr,
        )
        sys.exit(1)
    # sounddevice raises a plain OSError on import without the system library.
    if isinstance(exc, OSError) and "PortAudio library not found" in str(exc):
        print(
            f"Error: the {adapter} voice adapter records with PortAudio, a system "
            "library that is not installed.\n"
            "On Debian or Ubuntu: sudo apt install libportaudio2\n" + mock_hint,
            file=sys.stderr,
        )
        sys.exit(1)
    portaudio_error = getattr(sys.modules.get("sounddevice"), "PortAudioError", None)
    if portaudio_error is not None and isinstance(exc, portaudio_error):
        print(
            f"Error: could not record from a microphone ({exc}).\n"
            "Check that one is connected and is the default input device.\n" + mock_hint,
            file=sys.stderr,
        )
        sys.exit(1)
    raise exc


def cmd_listen(args: argparse.Namespace) -> None:
    """VC-01: Listen for one voice utterance, plan from it, and print the plan."""
    from apyrobo.voice import (
        MockVoiceAdapter, WhisperVoiceAdapter, PiperVoiceAdapter,
        OpenAIVoiceAdapter,
    )

    robot = _discover_or_exit(args.robot)
    # listen's --model is the speech model (Whisper size or Piper path), not
    # the LLM: passing it on made --provider claude --model small plan with
    # an LLM called "small". The LLM gets the provider alias's default model.
    provider, model_name = _resolve_provider(args.provider)
    try:
        agent = Agent(provider=provider, **({"model": model_name} if model_name else {}))
    except ValueError as exc:
        print(f"Error: {exc}\n\nAvailable providers:\n{_PROVIDER_TABLE}", file=sys.stderr)
        sys.exit(1)

    adapter_name = getattr(args, "adapter", "whisper")
    model_arg = getattr(args, "model", None)

    if adapter_name == "whisper":
        adapter = WhisperVoiceAdapter(model=model_arg or "base")
    elif adapter_name == "piper":
        adapter = PiperVoiceAdapter(model_path=model_arg)
    elif adapter_name == "openai":
        adapter = OpenAIVoiceAdapter()
    else:
        adapter = MockVoiceAdapter(listen_responses=["navigate to (1.0, 2.0)"])

    print(f"Adapter: {adapter_name}  Robot: {robot.robot_id}")
    print("Listening for one command…")

    try:
        text = adapter.listen()
    except Exception as exc:
        _voice_listen_failed(exc, adapter_name, "listen")
    if not text:
        print("(no speech detected)")
        return

    print(f"Heard: {text!r}")
    graph = agent.plan(text, robot)
    graph, _, reason = _rule_plan_check(
        agent, robot, SafetyEnforcer(robot), args.robot, text, graph
    )
    if reason is not None:
        print(reason)
        sys.exit(1)
    print(f"Plan: {len(graph)} skill(s)")
    for i, skill in enumerate(graph.get_execution_order(), 1):
        params = graph.get_parameters(skill.skill_id)
        print(f"  {i}. {skill.name} ({skill.skill_id})")
        for k, v in (params or {}).items():
            print(f"       {k}: {v}")


def cmd_voice(args: argparse.Namespace) -> None:
    """VC-01: Interactive voice control demo."""
    from apyrobo.voice import (
        MockVoiceAdapter, WhisperAdapter, OpenAIVoiceAdapter, voice_loop,
    )

    robot = _discover_or_exit(args.robot)
    provider, model = _resolve_provider(args.provider, getattr(args, "model", None))
    try:
        agent = Agent(provider=provider, **({"model": model} if model else {}))
    except ValueError as exc:
        print(f"Error: {exc}\n\nAvailable providers:\n{_PROVIDER_TABLE}", file=sys.stderr)
        sys.exit(1)

    adapter_map = {
        "mock": lambda: MockVoiceAdapter(["go to (2, 3)", "stop"]),
        "whisper": lambda: WhisperAdapter(),
        "openai": lambda: OpenAIVoiceAdapter(),
    }
    adapter = adapter_map[args.adapter]()

    if args.listen or args.adapter != "mock":
        print(f"Voice mode: {args.adapter} adapter")
        print(f"Robot:      {robot.robot_id}")
        print("Listening... (say 'stop' to exit)")
        print("-" * 50)

        def on_listen(text: str) -> None:
            print(f"  Heard: {text!r}")

        def on_result(result: Any) -> None:
            print(f"  Result: {result.status.value} "
                  f"({result.steps_completed}/{result.steps_total})")
            if result.error:
                print(f"  {result.error}")

        try:
            turns = voice_loop(
                agent=agent,
                robot=robot,
                adapter=adapter,
                max_turns=args.max_turns,
                on_listen=on_listen,
                on_result=on_result,
                robot_uri=args.robot,
            )
        except Exception as exc:
            _voice_listen_failed(exc, args.adapter, "voice --listen")
        print("-" * 50)
        print(f"Completed {len(turns)} turn(s)")
    else:
        print("Use --listen to start voice interaction")


# Reference to the pkg argparser, set during main() so cmd_pkg can print help.
_p_pkg: argparse.ArgumentParser | None = None

_PKG_COMMANDS = {
    "init": cmd_pkg_init,
    "pack": cmd_pkg_pack,
    "install": cmd_pkg_install,
    "remove": cmd_pkg_remove,
    "list": cmd_pkg_list,
    "info": cmd_pkg_info,
    "search": cmd_pkg_search,
    "validate": cmd_pkg_validate,
}


def cmd_pkg(args: argparse.Namespace) -> None:
    """Dispatch to the appropriate pkg sub-command."""
    if args.pkg_command is None:
        if _p_pkg is not None:
            _p_pkg.print_help()
        else:
            print("Usage: apyrobo pkg <subcommand>")
        return
    _PKG_COMMANDS[args.pkg_command](args)


# ---------------------------------------------------------------------------
# Serve command
# ---------------------------------------------------------------------------

def cmd_serve(args: argparse.Namespace) -> None:
    """Start an orchestration server (stdio adapter by default)."""
    from apyrobo.orchestration import (
        OrchestrationServer,
        StdioOrchestrationAdapter,
        WebSocketOrchestrationAdapter,
    )
    from apyrobo.orchestration.adapter import ServerStartError

    robot_uri: str = getattr(args, "robot", "mock://turtlebot4")
    profile_name: str | None = getattr(args, "profile", None)
    provider_name: str = getattr(args, "provider", "rule")
    transport: str = getattr(args, "transport", "stdio")
    execute_tasks: bool = getattr(args, "execute", False)
    ws_port: int = getattr(args, "ws_port", 8765)
    ws_host: str = getattr(args, "ws_host", "127.0.0.1")
    slack_port: int = getattr(args, "slack_port", 3000)
    slack_command: str = getattr(args, "slack_command", "/apyrobo")
    max_speed = getattr(args, "max_speed", 1.5)
    if not (isinstance(max_speed, (int, float)) and math.isfinite(max_speed) and max_speed > 0):
        print(f"Error: --max-speed must be a positive number, got {max_speed!r}", file=sys.stderr)
        sys.exit(2)

    if profile_name:
        from apyrobo.profiles import get_profile as _gp
        _profile = _gp(profile_name)
        _default_model: str | None = _profile.litellm_model
    else:
        _default_model = None

    provider, model = _resolve_provider(provider_name, _default_model)
    try:
        agent = Agent(provider=provider, **({"model": model} if model else {}))
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    robot = _discover_or_exit(robot_uri)
    mode_note = f" execute=on max_speed={max_speed:g}" if execute_tasks else ""

    if transport == "websocket":
        try:
            adapter = WebSocketOrchestrationAdapter(host=ws_host, port=ws_port)
        except ImportError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        print(
            f"apyrobo serve — robot={robot_uri} provider={provider} "
            f"transport=websocket host={ws_host} port={ws_port}{mode_note}",
            file=sys.stderr, flush=True,
        )
        if ws_host not in _LOOPBACK_HOSTS:
            what = "send tasks that drive the robot" if execute_tasks else "send tasks"
            print(
                f"warning: --ws-host {ws_host} accepts connections from other "
                f"machines, and the WebSocket server has no authentication: anyone "
                f"who can reach port {ws_port} can {what}. Use the default "
                f"--ws-host 127.0.0.1 unless you need remote clients.",
                file=sys.stderr, flush=True,
            )
    elif transport == "slack":
        try:
            from apyrobo.orchestration.slack_adapter import SlackOrchestrationAdapter
            adapter = SlackOrchestrationAdapter(
                port=slack_port,
                command=slack_command,
                default_robot=robot_uri,
            )
        except ImportError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        print(
            f"apyrobo serve — robot={robot_uri} provider={provider} "
            f"transport=slack command={slack_command} port={slack_port}",
            file=sys.stderr, flush=True,
        )
    else:
        adapter = StdioOrchestrationAdapter()
        print(
            f"apyrobo serve — robot={robot_uri} provider={provider} transport=stdio{mode_note}",
            file=sys.stderr, flush=True,
        )

    server = OrchestrationServer(
        adapter, agent, default_robot=robot, default_robot_uri=robot_uri,
        execute_tasks=execute_tasks,
        safety_policy=SafetyPolicy(max_speed=max_speed),
    )
    try:
        server.run()
    except ServerStartError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


# ---------------------------------------------------------------------------
# MCP server command
# ---------------------------------------------------------------------------

def _utf8_stdio() -> None:
    """Make stdio fit MCP: UTF-8 both ways, and bad input bytes never fatal.

    The default depends on the locale, and a strict decoder raises on one
    invalid byte, which the server would take for the client going away. With
    replacement that line reaches the parser and gets a JSON-RPC parse error.
    """
    for stream, errors in ((sys.stdin, "replace"), (sys.stdout, "strict")):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors=errors)


def _shutdown_ros2() -> None:
    """Stop the shared ROS 2 node, if a ros2:// robot started one.

    Without this, the executor's spin thread is still running at interpreter
    exit and the process aborts (exit -6) after the robot was stopped.
    """
    bridge = sys.modules.get("apyrobo.core.ros2_bridge")
    manager = getattr(bridge, "_ROS2NodeManager", None)
    if manager is None or not manager.started():
        return
    try:
        manager.shutdown()
    except Exception as exc:  # the robot is already stopped; just report it
        logging.getLogger(__name__).warning("MCP: ROS 2 shutdown failed: %s", exc)


def cmd_mcp(args: argparse.Namespace) -> None:
    """Serve the robot to an MCP client (Claude, Cursor, …) over stdio."""
    if getattr(args, "mcp_command", None) == "config":
        from apyrobo.mcp_clients import main as print_client_config

        sys.exit(print_client_config(args))
    if getattr(args, "mcp_command", None) == "selftest":
        from apyrobo.mcp_selftest import main as run_selftest

        sys.exit(run_selftest(args))
    if getattr(args, "mcp_command", None) == "keepout":
        from apyrobo.mcp_keepout import main as write_keepout

        sys.exit(write_keepout(args))
    if getattr(args, "mcp_command", None) == "audit":
        from apyrobo.mcp_audit import main as verify_audit

        if getattr(args, "audit_command", None) != "verify":
            print("Usage: apyrobo mcp audit verify PATH")
            sys.exit(2)
        sys.exit(verify_audit(args))

    from apyrobo.mcp_server import build_server, parse_zone

    try:
        zones = [parse_zone(z) for z in (getattr(args, "no_go", None) or [])]
        areas = [
            parse_zone(a, "allowed area") for a in (getattr(args, "allow_area", None) or [])
        ]
        server = build_server(
            robot_uri=args.robot,
            policy=args.policy,
            max_speed=args.max_speed,
            no_go_zones=zones,
            allowed_areas=areas,
            provider=args.provider,
            policy_file=getattr(args, "policy_file", None),
            confirm_moves=getattr(args, "confirm_moves", False),
            audit_log=getattr(args, "audit_log", None),
            max_move_seconds=getattr(args, "max_move_seconds", None),
            check_zones_during_move=getattr(args, "check_zones_during_move", False),
            watchdog_interval=getattr(args, "watchdog_interval", None),
        )
    except (ValueError, ImportError, RuntimeError, OSError) as exc:
        # Adapters report a missing ROS 2 install or an unreachable robot as
        # RuntimeError/ConnectionError; show their message, not a traceback.
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    policy = server.toolbox.enforcer.policy
    print(
        f"apyrobo mcp — robot={args.robot} policy={policy.name} "
        f"max_speed={policy.max_speed} no_go_zones={len(policy.collision_zones)} "
        f"allowed_areas={len(policy.allowed_areas)} "
        f"confirm_moves={'on' if getattr(server, 'confirm_moves', False) else 'off'} "
        f"audit_log={getattr(args, 'audit_log', None) or 'off'} "
        f"max_move_seconds={getattr(server, 'max_move_seconds', None) or 'off'} "
        f"check_zones_during_move={'on' if policy.check_zones_during_move else 'off'} "
        "(waiting for an MCP client on stdio)",
        file=sys.stderr, flush=True,
    )
    def on_signal(signum: int, _frame: Any) -> None:
        server.client_lost(f"signal {signum}")
        raise SystemExit(128 + signum)

    watched = [getattr(signal, n) for n in ("SIGTERM", "SIGHUP") if hasattr(signal, n)]
    with contextlib.suppress(ValueError):  # not the main thread: no handlers
        for signum in watched:
            signal.signal(signum, on_signal)
    code: Any = 0
    _utf8_stdio()
    try:
        server.serve(watch_client=True)
    except KeyboardInterrupt:
        pass
    except SystemExit as exc:
        code = exc.code
    finally:
        with contextlib.suppress(ValueError):
            for signum in watched:
                signal.signal(signum, signal.SIG_IGN)
        with contextlib.suppress(Exception):
            # Not stop(): on ros2:// that also ends a goal someone else sent.
            server.toolbox.enforcer.cancel()
        server.join_halt()
        _shutdown_ros2()
    if server.reader_running():
        # The stdin thread holds stdin's lock in a blocking read, and
        # interpreter shutdown aborts on that lock. The robot is stopped.
        sys.stderr.flush()
        os._exit(code if isinstance(code, int) else 1)
    if code:
        sys.exit(code)


# ---------------------------------------------------------------------------
# Conformance command
# ---------------------------------------------------------------------------

def cmd_conformance(args: argparse.Namespace) -> None:
    """Run the APYROBO Protocol conformance suite against a target."""
    from apyrobo.conformance import run_conformance

    target: str = args.target
    robot_uri: str = getattr(args, "robot", "mock://conformance-probe")
    timeout: float = getattr(args, "timeout", 15.0)
    as_json: bool = getattr(args, "json", False)
    output: str | None = getattr(args, "output", None)
    strict: bool = getattr(args, "strict", False)

    if "://" in target and not target.startswith(("ws://", "wss://")):
        print(
            "Note: adapter conformance issues real commands (move/stop/"
            "disconnect). Run against a simulator or mock, never a robot "
            "near people.",
            file=sys.stderr,
        )

    try:
        report = run_conformance(target, robot_uri=robot_uri, timeout=timeout)
    except (ValueError, ImportError, ConnectionError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)

    if output:
        with open(output, "w") as f:
            f.write(report.to_json() + "\n")
        print(f"Report written to {output}", file=sys.stderr)
    if as_json:
        print(report.to_json())
    else:
        print(report.render_text())

    summary = report.summary
    strict_fail = strict and summary["warn"] > 0
    if strict_fail and report.conformant:
        # The report says CONFORMANT (no MUST check failed), so say why
        # the run still exits 1; stderr keeps --json output parseable.
        print(
            "--strict treats SHOULD-level warnings as failures "
            f"({summary['warn']} here), so this run exits 1.",
            file=sys.stderr,
        )
    failed = not report.conformant or strict_fail
    sys.exit(1 if failed else 0)


# ---------------------------------------------------------------------------
# Policy command — natural language safety policies
# ---------------------------------------------------------------------------

_DEFAULT_POLICY_DB = "./apyrobo_policies.db"


def _policy_not_applied_note(policy: Any) -> str:
    """Say that a stored policy is not applied to motion, and what is."""
    note = (
        "  Applied to motion: no. Only 'apyrobo policy check' reads this store; "
        "apyrobo execute and apyrobo mcp do not."
    )
    params = policy.parameters or {}
    if policy.constraint_type == "speed_limit" and params.get("max_speed_ms"):
        hint = f"apyrobo mcp --max-speed {float(params['max_speed_ms']):g}"
    elif policy.constraint_type == "no_go_zone":
        hint = "apyrobo mcp --no-go X_MIN,Y_MIN,X_MAX,Y_MAX (or --policy-file)"
    else:
        return note
    return f"{note}\n  To enforce it on every move: {hint}"


def cmd_policy(args: argparse.Namespace) -> None:
    """apyrobo policy — manage natural language safety policies."""
    from apyrobo.safety.nl_policy import (
        CHECKED_CONSTRAINT_TYPES,
        NLPolicyParser,
        NLPolicyStore,
    )

    sub: str = getattr(args, "policy_command", "") or ""
    db_path: str = getattr(args, "db", _DEFAULT_POLICY_DB)
    as_json: bool = getattr(args, "json", False)
    store = NLPolicyStore(db_path)

    try:
        if sub == "add":
            description: str = getattr(args, "description", "")
            severity: str = getattr(args, "severity", "hard")
            if not (description or "").strip():
                print(
                    "Error: the policy description is empty; write the rule in "
                    "words, e.g. apyrobo policy add \"never exceed 0.5 m/s\".",
                    file=sys.stderr,
                )
                sys.exit(2)
            parser = NLPolicyParser(severity=severity)
            policy = parser.parse(description)
            store.add(policy)
            checked = policy.constraint_type in CHECKED_CONSTRAINT_TYPES
            if as_json:
                print(json.dumps(
                    {**policy.to_dict(), "checked": checked, "applied_to_motion": False},
                    indent=2,
                ))
            else:
                print(f"✓ Added policy [{policy.policy_id}]")
                print(f"  Type: {policy.constraint_type}")
                print(f"  Params: {policy.parameters}")
                print(f"  Severity: {policy.severity}")
                print(_policy_not_applied_note(policy))
            if not checked:
                print(
                    f"⚠️  Not checked: 'apyrobo policy check' never reports a "
                    f"{policy.constraint_type} policy as violated. It reads speed "
                    f"limits ('never exceed 0.5 m/s', or in km/h, mph, cm/s), battery reserves "
                    f"('always keep 20% battery') and no-go zones ('never enter "
                    f"the server room'); reword the rule that way, or remove it "
                    f"with 'apyrobo policy remove {policy.policy_id}'.",
                    file=sys.stderr,
                )
            elif policy.constraint_type == "no_go_zone" and policy.parameters.get("context"):
                print(
                    f"Note: the condition {policy.parameters['context']!r} is not "
                    f"checked; 'apyrobo policy check' refuses the zone at all times.",
                    file=sys.stderr,
                )

        elif sub == "list":
            show_all: bool = getattr(args, "all", False)
            policies = store.get_all_policies() if show_all else store.get_active_policies()
            if as_json:
                print(json.dumps([p.to_dict() for p in policies], indent=2))
            elif not policies:
                print("No safety policies defined.")
            else:
                active_label = "" if show_all else " (active)"
                print(f"Safety policies{active_label}:")
                print("-" * 70)
                for p in policies:
                    status = "" if p.active else " [INACTIVE]"
                    if p.constraint_type not in CHECKED_CONSTRAINT_TYPES:
                        status += " [not checked]"
                    print(f"  {p.summary()}{status}")

        elif sub == "remove":
            policy_id: str = getattr(args, "policy_id", "")
            if store.remove(policy_id):
                print(f"✓ Removed policy [{policy_id}]")
            else:
                print(f"Policy [{policy_id}] not found.", file=sys.stderr)
                sys.exit(1)

        elif sub == "check":
            action: str = getattr(args, "action", "")
            parser = NLPolicyParser()
            active_policies = store.get_active_policies()
            violations = parser.check_compliance(action, active_policies)
            unchecked = [
                p for p in active_policies
                if p.constraint_type not in CHECKED_CONSTRAINT_TYPES
            ]
            if as_json:
                print(json.dumps({
                    "action": action,
                    "violations": violations,
                    "not_checked": [p.policy_id for p in unchecked],
                }, indent=2))
                if violations:
                    sys.exit(1)
            else:
                if violations:
                    print(f"⚠️  {len(violations)} violation(s) for: {action!r}")
                    for v in violations:
                        print(f"  • {v}")
                else:
                    print(f"✓ No policy violations for: {action!r}")
                if unchecked:
                    print(
                        f"  {len(unchecked)} active polic"
                        f"{'y was' if len(unchecked) == 1 else 'ies were'} not checked:"
                    )
                    for p in unchecked:
                        print(
                            f"    [{p.policy_id}] {p.constraint_type}"
                            f" — {p.description[:60]}"
                        )
                if violations:
                    sys.exit(1)

        else:
            print("Usage: apyrobo policy <add|list|remove|check> [options]")
            print("  add <description>    Add a natural language safety policy")
            print("  list [--all]         List active (or all) policies")
            print("  remove <id>          Remove a policy by ID")
            print("  check <action>       Check if an action would violate policies")
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Registry command
# ---------------------------------------------------------------------------

def cmd_registry(args: argparse.Namespace) -> None:
    """apyrobo registry search/publish/install — skill package registry."""
    from apyrobo.registry import SkillRegistryClient, SkillPackage, PublishRequest

    registry_url: str = getattr(args, "registry_url", "https://registry.apyrobo.dev")
    sub: str = getattr(args, "registry_command", "") or ""
    as_json: bool = getattr(args, "json", False)

    client = SkillRegistryClient(registry_url)

    if sub == "search":
        query: str = getattr(args, "query", "")
        try:
            results = client.search(query)
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)

        if as_json:
            print(json.dumps([r.model_dump() for r in results], indent=2))
        elif not results:
            print(f"No packages found for {query!r}.")
        else:
            print(f"{'Package':<35} {'Version':<12} {'Description'}")
            print("-" * 80)
            for pkg in results:
                desc = pkg.description[:40] + ("…" if len(pkg.description) > 40 else "")
                print(f"{pkg.name:<35} {pkg.version:<12} {desc}")

    elif sub == "install":
        name: str = getattr(args, "package_name", "")
        version: str = getattr(args, "package_version", "latest") or "latest"
        dry_run: bool = getattr(args, "dry_run", False)
        try:
            if not dry_run:
                print(f"Fetching {name!r} ({version}) from {registry_url} …")
            ok = client.install(name, version, dry_run=dry_run)
            if ok and not dry_run:
                print(f"✓ Installed {name} ({version})")
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        except RuntimeError as exc:
            print(f"Install failed: {exc}", file=sys.stderr)
            sys.exit(1)

    elif sub == "publish":
        import os
        token: str = getattr(args, "token", "") or os.environ.get("APYROBO_REGISTRY_TOKEN", "")
        if not token:
            print(
                "Error: --token is required (or set APYROBO_REGISTRY_TOKEN env var)",
                file=sys.stderr,
            )
            sys.exit(1)

        # Read package metadata from a JSON file or build from args
        pkg_json: str | None = getattr(args, "pkg_json", None)
        if pkg_json:
            try:
                with open(pkg_json) as f:
                    pkg_data = json.load(f)
                pkg = SkillPackage(**pkg_data)
            except (FileNotFoundError, ValueError) as exc:
                print(f"Error reading package metadata: {exc}", file=sys.stderr)
                sys.exit(1)
        else:
            # Build from individual flags
            required = {"name", "version", "description", "author", "license",
                        "download_url", "checksum", "apyrobo_version_min"}
            missing = [f for f in required if not getattr(args, f, None)]
            if missing:
                flag_names = ", ".join("--" + f.replace("_", "-") for f in missing)
                print(f"Error: missing required fields: {flag_names}", file=sys.stderr)
                sys.exit(1)
            try:
                pkg = SkillPackage(
                    name=args.name,
                    version=args.version,
                    description=args.description,
                    author=args.author,
                    license=args.license,
                    download_url=args.download_url,
                    checksum=args.checksum,
                    apyrobo_version_min=args.apyrobo_version_min,
                    tags=(getattr(args, "tags", None) or []),
                )
            except ValueError as exc:
                print(f"Error: invalid package metadata: {exc}", file=sys.stderr)
                sys.exit(1)

        try:
            ok = client.publish(pkg, token)
            if ok:
                print(f"✓ Published {pkg.name} ({pkg.version}) to {registry_url}")
            else:
                print("Publish failed (registry returned non-ok status)", file=sys.stderr)
                sys.exit(1)
        except Exception as exc:
            print(f"Publish error: {exc}", file=sys.stderr)
            sys.exit(1)

    else:
        print("Usage: apyrobo registry <search|install|publish> [options]")
        print("  search <query>         Search the skill registry")
        print("  install <package>      Install a skill package")
        print("  publish                Publish a skill package")
        print(f"\nRegistry URL: {registry_url}")


# ---------------------------------------------------------------------------
# Profiles command
# ---------------------------------------------------------------------------

def cmd_profiles(args: argparse.Namespace) -> None:
    """List available compute profiles or show details for one profile."""
    from apyrobo.profiles import ProfileRegistry, get_profile as _get_profile

    sub = getattr(args, "profiles_command", None)
    name = getattr(args, "profile_name", None)
    as_json: bool = getattr(args, "json", False)

    reg = ProfileRegistry()

    if sub == "detect":
        from apyrobo.profiles.schema import detect_profile
        if not as_json:
            print("Scanning hardware and Ollama…")
        result = detect_profile()
        if as_json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            conf_icon = {"high": "✅", "medium": "⚡", "low": "⚠"}.get(result.confidence, "?")
            print(f"\n  Recommended profile: {result.recommended_profile}  {conf_icon} ({result.confidence} confidence)")
            print(f"  Reason: {result.reason}")
            print()
            print(f"  Ollama: {'running' if result.ollama_available else 'not detected'}", end="")
            if result.ollama_models:
                print(f"  ({len(result.ollama_models)} models: {', '.join(result.ollama_models[:3])}{'…' if len(result.ollama_models) > 3 else ''})")
            else:
                print()
            print(f"  GPU:    {'yes — ' + result.gpu_name if result.gpu_detected else 'not detected'}")
            print(f"  RAM:    {result.ram_gb:.0f} GB")
            if result.notes:
                print()
                for note in result.notes:
                    print(f"  ℹ  {note}")
            print()
            print(f"  To use: apyrobo execute 'your task' --profile {result.recommended_profile}")
        return

    if sub == "show" and name:
        profile = reg.get(name)
        if profile is None:
            print(f"Error: unknown profile '{name}'. Available: {', '.join(reg.names())}", file=sys.stderr)
            sys.exit(1)
        if as_json:
            print(json.dumps(profile.to_dict(), indent=2))
        else:
            d = profile.to_dict()
            print(f"Profile: {d['name']}")
            print(f"  {d['description']}")
            print(f"  LLM:        {d['llm_provider']} / {d['llm_model']}")
            if d["llm_api_base"]:
                print(f"  API base:   {d['llm_api_base']}")
            print(f"  Context:    {d['max_context_tokens']:,} tokens")
            print(f"  GPU:        {'yes (' + str(d['gpu_vram_gb']) + ' GB VRAM)' if d['gpu_available'] else 'no'}")
            print(f"  RAM:        {d['ram_gb']} GB")
            print(f"  Edge infer: {'yes' if d['edge_inference'] else 'no'}")
        return

    # Default (and 'list'): list all profiles
    profiles = reg.all()
    if as_json:
        print(json.dumps([p.to_dict() for p in profiles], indent=2))
    else:
        print(f"{'NAME':<20} {'LLM MODEL':<35} {'GPU':>5}  DESCRIPTION")
        print("-" * 80)
        for p in profiles:
            gpu = "yes" if p.gpu_available else "no"
            desc = p.description[:40] if len(p.description) > 40 else p.description
            print(f"{p.name:<20} {p.llm_model:<35} {gpu:>5}  {desc}")


# ---------------------------------------------------------------------------
# apyrobo init — scaffold a new pip-installable skill package
# ---------------------------------------------------------------------------

# Schemes reserved by first-party adapters: the eight spec/adapter-contract.md
# §1 lists, plus every other scheme apyrobo itself registers. A third-party
# adapter on one of these would never load, because get_adapter() finds the
# built-in class first. tests/test_cli_init_adapter.py checks this set against
# every @register_adapter in the package.
_FIRST_PARTY_SCHEMES = {
    "mock", "gazebo", "mqtt", "http", "ros2", "isaac", "unitree", "mujoco",
    "vda5050", "gazebo_native", "isaac_sim",
}


def _init_adapter_package(args: argparse.Namespace) -> None:
    """Scaffold a pip-installable capability adapter (apyrobo init --adapter).

    The generated package passes `apyrobo conformance <scheme>://test` with
    zero warnings out of the box; TODO markers show where the platform's
    real client goes.
    """
    import pathlib
    import re
    import textwrap

    scheme: str = args.name.lower().strip()
    if not re.match(r"^[a-z][a-z0-9+.-]*$", scheme):
        print(
            f"Error: {scheme!r} is not a valid URI scheme "
            "(lowercase letter, then lowercase/digits/+.-).",
            file=sys.stderr,
        )
        sys.exit(1)
    if scheme in _FIRST_PARTY_SCHEMES:
        print(
            f"Error: scheme {scheme!r} collides with a first-party adapter "
            f"(spec/adapter-contract.md §1). Pick another name.",
            file=sys.stderr,
        )
        sys.exit(1)

    pkg_name = "apyrobo-adapter-" + scheme.replace("+", "-").replace(".", "-")
    module_name = "apyrobo_adapter_" + re.sub(r"[^a-z0-9]", "_", scheme)
    class_name = (
        "".join(part.capitalize() for part in re.split(r"[^a-z0-9]", scheme))
        + "Adapter"
    )
    out_dir = pathlib.Path(getattr(args, "directory", None) or scheme)

    if out_dir.exists() and not getattr(args, "force", False):
        print(
            f"Error: directory '{out_dir}' already exists. Use --force to overwrite.",
            file=sys.stderr,
        )
        sys.exit(1)

    src_dir = out_dir / "src" / module_name
    tests_dir = out_dir / "tests"
    src_dir.mkdir(parents=True, exist_ok=True)
    tests_dir.mkdir(parents=True, exist_ok=True)

    author = getattr(args, "author", "") or ""
    description = (
        getattr(args, "description", "")
        or f"APYROBO capability adapter for {scheme} robots"
    )
    # The description lands in a TOML string and a Python docstring, and the
    # scheme in a TOML key: written raw, a quote or backslash broke
    # pyproject.toml or __init__.py, and a '.' or '+' in the scheme (valid in
    # a URI scheme) split the entry-point key or failed to parse.
    doc_description = description.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
    # The generated tests, CI and next steps use apyrobo.conformance and the
    # `apyrobo conformance` command. Neither is in 4.0.0, so a ">=4.0.0" floor
    # let pip resolve a release where the scaffold's own tests cannot import.
    # Require at least the release that wrote the scaffold.
    apyrobo_floor = _scaffold_apyrobo_floor()

    (out_dir / "pyproject.toml").write_text(textwrap.dedent(f"""\
        [build-system]
        requires = ["setuptools>=68"]
        build-backend = "setuptools.build_meta"

        [project]
        name = "{pkg_name}"
        version = "0.1.0"
        description = {json.dumps(description, ensure_ascii=False)}
        requires-python = ">=3.10"
        dependencies = ["apyrobo>={apyrobo_floor}"]
        {('authors = [{name = ' + json.dumps(author, ensure_ascii=False) + '}]') if author else ""}

        # apyrobo resolves {scheme}://<robot> to this class automatically —
        # no import needed on the caller's side.
        [project.entry-points."apyrobo.adapters"]
        "{scheme}" = "{module_name}:{class_name}"

        [project.optional-dependencies]
        dev = ["pytest>=8.0", "jsonschema>=4.21"]

        [tool.pytest.ini_options]
        testpaths = ["tests"]
    """))

    (src_dir / "__init__.py").write_text(textwrap.dedent(f"""\
        \"\"\"{pkg_name} — {doc_description}.\"\"\"
        from .adapter import {class_name}

        __all__ = ["{class_name}"]
    """))

    (src_dir / "adapter.py").write_text(textwrap.dedent(f'''\
        """Capability adapter for the {scheme}:// URI scheme.

        Behavioral contract: spec/adapter-contract.md in the apyrobo repo.
        Verify at any time with:

            apyrobo conformance {scheme}://test-unit --strict
        """
        from __future__ import annotations

        import logging
        import math
        from typing import Any

        from apyrobo.core.adapters import CapabilityAdapter
        from apyrobo.core.schemas import (
            AdapterState,
            Capability,
            CapabilityType,
            RobotCapability,
        )

        logger = logging.getLogger(__name__)


        class {class_name}(CapabilityAdapter):
            """Translates APYROBO semantic commands into the {scheme} platform.

            Replace the TODO bodies with calls into your platform's SDK,
            driver, or protocol. Keep three rules in mind:

            * ``get_capabilities`` MUST be truthful — declare only what the
              hardware can actually do.
            * ``stop()`` is the safety-critical path: it MUST work in every
              adapter state and MUST NOT block or raise.
            * Commands while disconnected SHOULD fail fast (raise), never
              queue silently.
            """

            def __init__(self, robot_name: str, **kwargs: Any) -> None:
                super().__init__(robot_name, **kwargs)
                self._position: tuple[float, float] = (0.0, 0.0)
                self._orientation = 0.0
                self._max_speed = float(kwargs.get("max_speed", 1.0))
                # TODO: create your platform client here (SDK handle,
                # socket, serial port, …) and connect it.
                self._state = AdapterState.CONNECTED

            # ------------------------------------------------------------
            # Required operations
            # ------------------------------------------------------------

            def get_capabilities(self) -> RobotCapability:
                # TODO: query the platform and declare ONLY real abilities.
                return RobotCapability(
                    robot_id=self.robot_name,
                    name=f"{class_name.replace('Adapter', '')}-{{self.robot_name}}",
                    capabilities=[
                        Capability(
                            capability_type=CapabilityType.NAVIGATE,
                            name="navigate_to",
                            description="Move to a 2D position",
                            parameters={{"x": "float", "y": "float",
                                        "speed": "float (optional)"}},
                        ),
                    ],
                    max_speed=self._max_speed,
                )

            def move(self, x: float, y: float, speed: float | None = None) -> None:
                self._require_connected("move")
                # No speed = drive at the cap. 0, negative, NaN or inf is a
                # bug upstream: refuse it rather than drive at full speed.
                if speed is None:
                    effective = self._max_speed
                elif not math.isfinite(speed) or speed <= 0:
                    raise ValueError(
                        f"speed must be a positive number of m/s, got {{speed!r}}"
                    )
                else:
                    effective = min(speed, self._max_speed)
                # TODO: send the motion command to the platform.
                logger.info("%s: move to (%.2f, %.2f) at %.2f m/s",
                            self.robot_name, x, y, effective)
                self._position = (x, y)

            def stop(self) -> None:
                # Safety-critical: works in every state, never blocks or raises.
                # TODO: send the platform's emergency/idempotent stop here.
                logger.info("%s: stop", self.robot_name)

            # ------------------------------------------------------------
            # Optional operations — delete any you don't support (the base
            # class defaults keep the documented no-op semantics).
            # ------------------------------------------------------------

            def rotate(self, angle_rad: float, speed: float | None = None) -> None:
                self._require_connected("rotate")
                # TODO: send the rotation (positive = counter-clockwise).
                self._orientation = (self._orientation + angle_rad) % (2 * math.pi)

            def get_position(self) -> tuple[float, float]:
                # TODO: read the platform's pose estimate.
                return self._position

            def get_orientation(self) -> float:
                return self._orientation

            def get_health(self) -> dict[str, Any]:
                # TODO: add battery_pct / uptime_s / errors when available.
                return {{
                    "state": self._state.value,
                    "adapter": type(self).__name__,
                    "robot": self.robot_name,
                }}

            # ------------------------------------------------------------
            # Helpers
            # ------------------------------------------------------------

            def _require_connected(self, operation: str) -> None:
                """Fail fast instead of queueing commands while disconnected —
                a queued move executing on reconnect is a safety hazard."""
                if not self.is_connected:
                    raise ConnectionError(
                        f"{{operation}}: {{self.robot_name}} is not connected"
                    )
    '''))

    (tests_dir / "__init__.py").write_text("")

    (tests_dir / "test_adapter.py").write_text(textwrap.dedent(f'''\
        """Contract tests for {pkg_name}.

        The conformance test is the one that matters: it runs the full
        adapter contract from spec/adapter-contract.md.
        """
        from apyrobo.conformance import run_conformance
        from apyrobo.core.adapters import register_adapter_class

        from {module_name} import {class_name}

        register_adapter_class("{scheme}", {class_name})


        def test_passes_protocol_conformance():
            report = run_conformance("{scheme}://test-unit")
            assert report.conformant, report.render_text()
            # --strict bar: no SHOULD-level warnings either.
            assert report.summary["warn"] == 0, report.render_text()


        def test_move_updates_position():
            adapter = {class_name}("test-unit")
            adapter.move(1.0, 2.0)
            assert adapter.get_position() == (1.0, 2.0)
            adapter.stop()
    '''))

    (out_dir / "README.md").write_text(textwrap.dedent(f"""\
        # {pkg_name}

        {description}

        ## Quick start

        ```bash
        pip install -e ".[dev]"

        # The entry point registers the {scheme}:// scheme automatically:
        apyrobo discover "{scheme}://my-robot"
        apyrobo conformance "{scheme}://my-robot" --strict
        ```

        ## Implementing

        Fill in the `TODO` markers in `src/{module_name}/adapter.py`, keeping
        the [adapter contract](https://github.com/apyrobo/Apyrobo/blob/main/spec/adapter-contract.md)
        green as you go:

        ```bash
        pytest                                        # contract + conformance
        apyrobo conformance "{scheme}://test" --strict --output conformance-report.json
        ```

        Commit `conformance-report.json` to claim the
        [APYROBO Conformant badge](https://github.com/apyrobo/Apyrobo/blob/main/docs/conformance.md).
    """))

    gh_dir = out_dir / ".github" / "workflows"
    gh_dir.mkdir(parents=True, exist_ok=True)
    (gh_dir / "ci.yml").write_text(textwrap.dedent(f"""\
        name: CI

        on: [push, pull_request]

        jobs:
          test:
            runs-on: ubuntu-latest
            steps:
              - uses: actions/checkout@v4
              - uses: actions/setup-python@v5
                with:
                  python-version: "3.12"
              - run: pip install -e ".[dev]"
              - run: pytest
              - run: apyrobo conformance "{scheme}://ci" --strict
    """))

    print(f"Created: {out_dir}/")
    print(f"  Package:  {pkg_name}")
    print(f"  Module:   {module_name}")
    print(f"  Adapter:  {class_name}  (URI scheme: {scheme}://…)")
    print()
    print("Next steps:")
    print(f"  cd {out_dir}")
    print('  pip install -e ".[dev]"')
    print(f"  apyrobo conformance \"{scheme}://test\" --strict")
    print("  pytest")
    print()
    print(f"Then implement the TODOs in src/{module_name}/adapter.py, keeping")
    print("conformance green. Guide: docs/adapter_authoring.md")


def cmd_init(args: argparse.Namespace) -> None:
    """Scaffold a new pip-installable APYROBO skill package or adapter."""
    import pathlib
    import textwrap

    if getattr(args, "adapter", False):
        _init_adapter_package(args)
        return

    raw_name: str = args.name.lower().strip()
    # The name becomes a directory, a pip name, a module and a function name,
    # so anything else (a space, a dot, a leading digit) printed a package
    # that could not be installed or imported.
    if not re.fullmatch(r"[a-z][a-z0-9_-]*", raw_name):
        suggestion = re.sub(r"[^a-z0-9]+", "-", raw_name).strip("-_")
        hint = ""
        if suggestion and re.fullmatch(r"[a-z][a-z0-9_-]*", suggestion):
            hint = f" Try: apyrobo init {suggestion}"
        print(
            f"Error: {args.name!r} is not a valid skill package name "
            f"(a lowercase letter, then lowercase letters, digits, - or _).{hint}",
            file=sys.stderr,
        )
        sys.exit(1)
    # Normalise to kebab-case for the package name, snake_case for the module
    pkg_name = "apyrobo-skills-" + raw_name.replace("_", "-")
    module_name = "apyrobo_skills_" + raw_name.replace("-", "_")
    out_dir = pathlib.Path(getattr(args, "directory", None) or raw_name)

    if out_dir.exists() and not getattr(args, "force", False):
        print(f"Error: directory '{out_dir}' already exists. Use --force to overwrite.", file=sys.stderr)
        sys.exit(1)

    src_dir = out_dir / "src" / module_name
    tests_dir = out_dir / "tests"
    src_dir.mkdir(parents=True, exist_ok=True)
    tests_dir.mkdir(parents=True, exist_ok=True)

    author = getattr(args, "author", "") or ""
    description = getattr(args, "description", "") or f"APYROBO skill package for {raw_name}"

    # pyproject.toml
    (out_dir / "pyproject.toml").write_text(textwrap.dedent(f"""\
        [build-system]
        requires = ["setuptools>=68"]
        build-backend = "setuptools.build_meta"

        [project]
        name = "{pkg_name}"
        version = "0.1.0"
        description = {json.dumps(description, ensure_ascii=False)}
        requires-python = ">=3.10"
        dependencies = ["apyrobo>=3.0.0"]
        {('authors = [{name = ' + json.dumps(author, ensure_ascii=False) + '}]') if author else ""}

        [project.entry-points."apyrobo.skills"]
        {module_name} = "{module_name}:register"

        [tool.pytest.ini_options]
        testpaths = ["tests"]
    """))

    # src/<module>/__init__.py
    (src_dir / "__init__.py").write_text(textwrap.dedent(f"""\
        \"\"\"APYROBO skill package: {pkg_name}.\"\"\"
        from .skills import register

        __all__ = ["register"]
    """))

    # src/<module>/skills.py
    skill_fn_name = raw_name.replace("-", "_")
    (src_dir / "skills.py").write_text(textwrap.dedent(f"""\
        \"\"\"Skills for {pkg_name}.\"\"\"
        from apyrobo.skills.decorators import skill
        from apyrobo.skills.library import SkillLibrary


        @skill(
            description="Example skill — say hello from {raw_name}",
            capability="custom",
        )
        def {skill_fn_name}_hello(robot, message: str = "hello") -> bool:
            print(f"[{raw_name}] {{message}}")
            return True


        def register() -> None:
            \"\"\"Wire this package's @skill functions into APYROBO's skill registry.

            Call it after importing the package. The apyrobo.skills entry point
            in pyproject.toml names this function; apyrobo test-skill loads it,
            nothing else in APYROBO does automatically yet.
            \"\"\"
            SkillLibrary.from_decorated()
    """))

    # tests/__init__.py
    (tests_dir / "__init__.py").write_text("")

    # tests/test_skills.py
    (tests_dir / "test_skills.py").write_text(textwrap.dedent(f"""\
        \"\"\"Smoke tests for {pkg_name}.\"\"\"
        import pytest
        from apyrobo.core.robot import Robot


        @pytest.fixture
        def robot():
            return Robot.discover("mock://test")


        def test_{skill_fn_name}_hello(robot):
            from {module_name}.skills import {skill_fn_name}_hello
            assert {skill_fn_name}_hello(robot) is True


        def test_{skill_fn_name}_hello_custom_message(robot):
            from {module_name}.skills import {skill_fn_name}_hello
            assert {skill_fn_name}_hello(robot, message="world") is True
    """))

    # README.md
    (out_dir / "README.md").write_text(textwrap.dedent(f"""\
        # {pkg_name}

        {description}

        ## Quick start

        ```bash
        pip install -e . pytest
        pytest
        ```

        ```python
        import {module_name}
        from apyrobo.core.robot import Robot

        {module_name}.register()
        {module_name}.skills.{skill_fn_name}_hello(Robot.discover("mock://test"))
        ```
    """))

    # .github/workflows/ci.yml
    gh_dir = out_dir / ".github" / "workflows"
    gh_dir.mkdir(parents=True, exist_ok=True)
    (gh_dir / "ci.yml").write_text(textwrap.dedent(f"""\
        name: CI

        on: [push, pull_request]

        jobs:
          test:
            runs-on: ubuntu-latest
            steps:
              - uses: actions/checkout@v4
              - uses: actions/setup-python@v5
                with:
                  python-version: "3.12"
              - run: pip install apyrobo pytest
              - run: pip install -e .
              - run: pytest
    """))

    print(f"Created: {out_dir}/")
    print(f"  Package:  {pkg_name}")
    print(f"  Module:   {module_name}")
    print(f"  Skill:    {skill_fn_name}_hello")
    print()
    print("Next steps:")
    print(f"  cd {out_dir}")
    print("  pip install -e . pytest")
    print("  pytest")


# ---------------------------------------------------------------------------
# apyrobo shell — interactive REPL with robot + skills pre-loaded
# ---------------------------------------------------------------------------

def cmd_shell(args: argparse.Namespace) -> None:
    """Drop into a Python REPL with robot, agent, and all skills pre-imported."""
    import code as _code

    robot_uri: str = getattr(args, "robot", "mock://turtlebot4")
    provider_name: str = getattr(args, "provider", "rule")
    max_speed = getattr(args, "max_speed", 1.5)
    if not (isinstance(max_speed, (int, float)) and math.isfinite(max_speed) and max_speed > 0):
        print(f"Error: --max-speed must be a positive number, got {max_speed!r}", file=sys.stderr)
        sys.exit(2)

    print(f"Connecting to {robot_uri!r} …")
    try:
        raw_robot = Robot.discover(robot_uri)
    except Exception as exc:
        print(f"Error: could not connect to {robot_uri!r}: {exc}", file=sys.stderr)
        sys.exit(1)

    # ``robot`` goes through the SafetyEnforcer like every other command;
    # ``raw_robot`` is there for a user who wants to bypass it on purpose.
    robot = SafetyEnforcer(raw_robot, policy=SafetyPolicy(max_speed=max_speed))

    provider, model = _resolve_provider(provider_name)
    try:
        agent = Agent(provider=provider, **({"model": model} if model else {}))
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    caps = robot.capabilities()

    from apyrobo.skills.skill import BUILTIN_SKILLS
    from apyrobo.skills.executor import SkillExecutor, SkillGraph

    banner = (
        "\n"
        "  APYROBO Interactive Shell\n"
        "  ─────────────────────────────────────────────────────\n"
        f"  robot    → {caps.name!r} ({robot_uri}) through the SafetyEnforcer, "
        f"max speed {max_speed:g} m/s\n"
        "  raw_robot → the same robot with no safety checks\n"
        f"  agent    → {provider} provider\n"
        f"  skills   → {len(BUILTIN_SKILLS)} built-in skills available\n"
        "\n"
        "  Try:\n"
        "    graph = agent.plan('go to (2, 1)', robot)\n"
        "    graph.get_execution_order()\n"
        "    SkillExecutor(robot).execute_graph(graph).status\n"
        "    robot.move(1.0, 0.0)\n"
        "    robot.capabilities()\n"
        "\n"
        "  Type exit() or Ctrl-D to quit.\n"
    )

    local_ns: dict = {
        "robot": robot,
        "raw_robot": raw_robot,
        "agent": agent,
        "Robot": Robot,
        "Agent": Agent,
        "SkillGraph": SkillGraph,  # type: ignore[possibly-undefined]
        "SkillExecutor": SkillExecutor,
        "skills": BUILTIN_SKILLS,
        "BUILTIN_SKILLS": BUILTIN_SKILLS,
    }

    _code.interact(banner=banner, local=local_ns, exitmsg="Goodbye.")


# ---------------------------------------------------------------------------
# apyrobo tutorial — interactive guided walkthrough (mock mode only)
# ---------------------------------------------------------------------------

_TUTORIAL_STEPS = [
    {
        "title": "Step 1 — Discover a robot",
        "description": (
            "APYROBO talks to robots through URIs like ros2://turtlebot4 or mock://test.\n"
            "The 'mock://' prefix spins up an in-process simulator — no hardware needed."
        ),
        "code": "robot = Robot.discover('mock://turtlebot4')\nprint(robot.capabilities().name)",
    },
    {
        "title": "Step 2 — Inspect capabilities",
        "description": (
            "Every robot exposes its capabilities so the planner knows what it can do.\n"
            "The mock TurtleBot4 supports navigation, rotation, and pick-and-place."
        ),
        "code": "caps = robot.capabilities()\nfor c in caps.capabilities:\n    print(f'  {c.name}: {c.description}')",
    },
    {
        "title": "Step 3 — Plan a task",
        "description": (
            "The Agent turns a natural-language task into a skill graph.\n"
            "The built-in rule-based planner works without any API key; it reads\n"
            "coordinates, so give it a place like (2, 1) rather than a name."
        ),
        "code": "agent = Agent(provider='rule')\ngraph = agent.plan('go to (2, 1)', robot)\nfor s in graph.get_execution_order():\n    print(f'  {s.skill_id}: {s.name}')",
    },
    {
        "title": "Step 4 — Execute the plan",
        "description": (
            "SkillExecutor runs each skill in the graph, respecting dependencies.\n"
            "It checks no safety limits itself: a raw robot moves unchecked. Wrap the\n"
            "robot in a SafetyEnforcer (default policy caps speed at 1.5 m/s) and give\n"
            "the executor that, so every move is checked against the policy."
        ),
        "code": (
            "from apyrobo.skills.executor import SkillExecutor\n"
            "from apyrobo.safety.enforcer import SafetyEnforcer\n"
            "safe_robot = SafetyEnforcer(robot)\n"
            "executor = SkillExecutor(safe_robot)\n"
            "result = executor.execute_graph(graph)\n"
            "print('Result:', result.status.value)"
        ),
    },
    {
        "title": "Step 5 — Write your own skill",
        "description": (
            "Skills are plain Python functions decorated with @skill.\n"
            "They receive the robot and any parameters, and return True on success."
        ),
        "code": (
            "from apyrobo.skills.decorators import skill\n\n"
            "@skill(name='wave', description='Wave the robot arm')\n"
            "def wave(robot, repetitions: int = 3) -> bool:\n"
            "    for i in range(repetitions):\n"
            "        print(f'  wave {i+1}/{repetitions}')\n"
            "    return True\n\n"
            "wave(robot)"
        ),
    },
    {
        "title": "Step 6 — Test a skill",
        "description": (
            "apyrobo test-skill runs a skill against a mock robot and prints timing.\n"
            "For your own skill files: apyrobo test-skill my_skill.py"
        ),
        "code": None,  # command-line demo
        "cli": (
            "apyrobo test-skill navigate_to --robot mock://turtlebot4"
            " --params '{\"x\": 1.0, \"y\": 2.0}'"
        ),
    },
]


def cmd_dashboard(args: argparse.Namespace) -> None:
    """Start the HTMX live dashboard connected to a robot."""
    robot_uri: str = getattr(args, "robot", "mock://turtlebot4")
    port: int = getattr(args, "port", 8000)
    host: str = getattr(args, "host", "127.0.0.1")

    # Checked before connecting. The MCP SDK installs uvicorn without fastapi.
    missing = "uvicorn"
    try:
        import uvicorn  # type: ignore[import]
        missing = "fastapi"
        import fastapi  # type: ignore[import]  # noqa: F401
    except ImportError:
        print(
            f"Error: {missing} is required for the dashboard.\n"
            "Install with: pip install 'apyrobo[dashboard]'",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Connecting to {robot_uri!r} …")
    try:
        robot = Robot.discover(robot_uri)
        caps = robot.capabilities()
        print(f"Connected: {caps.name}")
    except Exception as exc:
        print(f"Error: could not connect to {robot_uri!r}: {exc}", file=sys.stderr)
        sys.exit(1)

    from apyrobo.dashboard import RobotDashboard
    audit_log: str | None = getattr(args, "audit_log", None)
    dash = RobotDashboard(robot, robot_uri=robot_uri, audit_log=audit_log)
    app = dash.create_fastapi_app()

    print(f"Dashboard starting on http://{host}:{port}")
    if host not in _LOOPBACK_HOSTS:
        seen = "see the robot's status and safety events"
        if audit_log is not None:
            seen = "see the robot's status, safety events and audit log"
        _warn_open_host(host, port, seen)
    print("  Press Ctrl+C to stop\n")
    uvicorn.run(app, host=host, port=port, log_level="warning")


def cmd_tutorial(args: argparse.Namespace) -> None:
    """Interactive guided walkthrough — runs entirely in mock mode, no hardware needed."""
    interactive: bool = not getattr(args, "non_interactive", False)

    print()
    print("  ╔══════════════════════════════════════════════════╗")
    print("  ║   APYROBO Interactive Tutorial                   ║")
    print("  ║   Zero hardware required — runs in mock mode     ║")
    print("  ╚══════════════════════════════════════════════════╝")
    print()

    from apyrobo.core.robot import Robot as _Robot
    from apyrobo.skills.agent import Agent as _Agent

    ns: dict = {"Robot": _Robot, "Agent": _Agent}

    finished = True
    for i, step in enumerate(_TUTORIAL_STEPS, 1):
        total = len(_TUTORIAL_STEPS)
        print(f"  ┌─ {step['title']} ({i}/{total})")
        print(f"  │")
        for line in step["description"].splitlines():
            print(f"  │  {line}")
        print(f"  │")

        if step.get("cli"):
            print(f"  │  $ {step['cli']}")
        elif step.get("code"):
            for line in step["code"].splitlines():
                print(f"  │  >>> {line}" if not line.startswith(" ") else f"  │  ... {line}")

        print(f"  │")

        if interactive and i < total:
            try:
                inp = input("  └─ Press Enter to continue (or 'q' to quit) … ").strip().lower()
            except EOFError:
                # No terminal to read from (piped or closed stdin): say how to
                # see every step instead of stopping after the first one.
                print()
                print(f"  No input to read, so the tutorial stopped at step {i} of {total}.")
                print(
                    "  Run 'apyrobo tutorial --non-interactive' to see every step"
                    " without pausing."
                )
                finished = False
                break
            except KeyboardInterrupt:
                print()
                print("  Exiting tutorial. Run 'apyrobo tutorial' any time to restart.")
                finished = False
                break
            if inp in ("q", "quit", "exit"):
                print("  Exiting tutorial. Run 'apyrobo tutorial' any time to restart.")
                finished = False
                break
        else:
            print(f"  └─")

        if step.get("code") and not step.get("cli"):
            try:
                exec(step["code"], ns)  # noqa: S102
            except Exception as exc:
                print(f"  (this step failed: {type(exc).__name__}: {exc})")

        print()

    if not finished:
        print()
        return

    print("  Tutorial complete!")
    print("  Explore further:")
    print("    apyrobo mcp selftest --max-speed 0.5 --no-go 2,2,4,4   "
          "# check the safety policy, then connect an AI client")
    print("    apyrobo shell --robot mock://turtlebot4   # interactive REPL")
    print("    apyrobo init my-robot                     # scaffold a skill package")
    print("    apyrobo doctor                            # diagnose your environment")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

# Flags whose value is a comma-separated rectangle. A corner may be negative,
# and argparse takes "-1.7,-50,..." for an unknown option, not a value.
_RECTANGLE_FLAGS = ("--no-go", "--allow-area")
_RECTANGLE_VALUE = re.compile(r"-[\d.][\d.,eE+-]*$")


def _bind_rectangle_values(argv: list[str]) -> list[str]:
    """Rewrite ``--no-go -1,-2,3,4`` as ``--no-go=-1,-2,3,4`` so argparse accepts it."""
    bound: list[str] = []
    for arg in argv:
        if bound and bound[-1] in _RECTANGLE_FLAGS and _RECTANGLE_VALUE.match(arg):
            bound[-1] = f"{bound[-1]}={arg}"
        else:
            bound.append(arg)
    return bound


class _ArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that names a mistyped option instead of blaming its value.

    On a command with sub-commands (``apyrobo mcp``, ``apyrobo`` itself),
    argparse sets an unknown option aside and then reads its value as the
    sub-command, so ``apyrobo mcp --max-sped 0.3`` used to fail with
    "invalid choice: '0.3' (choose from 'config', ...)". This names the
    option and suggests the closest real one.
    """

    _argv: list[str]

    def parse_known_args(self, args=None, namespace=None):  # type: ignore[override]
        self._argv = list(sys.argv[1:] if args is None else args)
        return super().parse_known_args(args, namespace)

    def error(self, message: str):  # type: ignore[override]
        rereading = getattr(self, "_rereading", False)
        if message.startswith("unrecognized arguments: ") and not rereading:
            # Parse again to learn which sub-command the extras were typed after.
            self._rereading = True
            namespace, extras = self.parse_known_args(getattr(self, "_argv", []))
            if extras:
                _refuse_extra_arguments(self, namespace, extras)
        match = re.match(r"argument \w+: invalid choice: '(.*)' \(choose from", message)
        argv = getattr(self, "_argv", [])
        if match:
            for prev, arg in zip(argv, argv[1:], strict=False):
                flag = prev.split("=", 1)[0]
                if (arg == match.group(1) and flag.startswith("-")
                        and flag not in self._option_string_actions):
                    known = [o for o in self._option_string_actions if o.startswith("--")]
                    close = difflib.get_close_matches(flag, known, n=1, cutoff=0.75)
                    hint = f" (did you mean {close[0]}?)" if close else ""
                    message = f"unrecognized argument: {flag}{hint}"
                    break
        policy = re.match(r"argument --policy: invalid choice: '(.*)' \(choose from", message)
        if policy and "--policy-file" in self._option_string_actions:
            message += f"; to load a policy file, use --policy-file {policy.group(1)}"
        super().error(message)


def _refuse_extra_arguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace, extras: list[str],
) -> None:
    """Report arguments no parser took from the command they were typed after.

    ``apyrobo execute "go to (3, 3)" --simulate`` used to print the top-level
    usage with all sub-commands and "apyrobo: error: unrecognized arguments:
    --simulate". Report it from ``apyrobo execute`` instead, with its usage,
    and say which option was meant or which command takes it.
    """
    target, top_sub = parser, None
    while True:
        sub = next((a for a in target._actions
                    if isinstance(a, argparse._SubParsersAction)), None)
        chosen = getattr(args, sub.dest, None) if sub else None
        if not sub or chosen not in sub.choices:
            break
        top_sub = top_sub or sub
        target = sub.choices[chosen]
    message = f"unrecognized arguments: {' '.join(extras)}"
    flag = next((e.split("=", 1)[0] for e in extras if e.startswith("--")), None)
    if flag:
        known = [o for o in target._option_string_actions if o.startswith("--")]
        close = difflib.get_close_matches(flag, known, n=1, cutoff=0.75)
        others = [f"apyrobo {name}" for name, p in (top_sub.choices if top_sub else {}).items()
                  if p is not target and flag in p._option_string_actions]
        if close:
            message += f" (did you mean {close[0]}?)"
        elif others:
            message += f" ({flag} is an option of {', '.join(others[:3])})"
    argparse.ArgumentParser.error(target, message)


def _add_robot_alias(p: argparse.ArgumentParser) -> None:
    """Let a command that takes the robot URI as a positional also take --robot.

    discover and connect read the URI as a positional while execute, plan,
    test-skill and mcp take ``--robot URI``, so ``apyrobo connect --robot
    mock://a`` failed with "unrecognized arguments: --robot".
    """
    p.add_argument("--robot", dest="robot_flag", default=None, metavar="URI",
                   help="Same as the URI argument, for consistency with the other commands")


def _resolve_robot_alias(p: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Fill ``args.uri`` from --robot, or exit 2 if neither or two different URIs are given."""
    flag = args.robot_flag
    if args.uri is None and flag is None:
        p.error("the following arguments are required: uri (or --robot URI)")
    if args.uri is not None and flag is not None and args.uri != flag:
        p.error(f"give the robot URI once: got {args.uri!r} and --robot {flag!r}")
    if args.uri is None:
        args.uri = flag


class _ShortLogFormatter(logging.Formatter):
    """Format log records for people: ``apyrobo: warning: <message>``.

    Used unless -v is given; -v keeps logging's default format, which names
    the module that logged the line.
    """

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        if record.exc_info:
            message = f"{message}\n{self.formatException(record.exc_info)}"
        return f"apyrobo: {record.levelname.lower()}: {message}"


def _apyrobo_version() -> str:
    from apyrobo.__version__ import __version__
    return __version__


def _scaffold_apyrobo_floor() -> str:
    """The release part of the running apyrobo version ("4.2.0rc1" -> "4.2.0")."""
    match = re.match(r"\d+(?:\.\d+)*", _apyrobo_version())
    return match.group(0) if match else "0"


def main() -> None:
    parser = _ArgumentParser(
        prog="apyrobo",
        description=(
            "APYROBO — safety layer between AI agents and robots: an MCP server "
            "that clamps speed, refuses moves into no-go zones and can log every "
            "motion decision. Start with: apyrobo mcp selftest"
        ),
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")
    parser.add_argument(
        "-V", "--version", action="version",
        version=f"apyrobo {_apyrobo_version()}",
        help="Print the installed apyrobo version and exit",
    )
    sub = parser.add_subparsers(dest="command")

    # discover
    p_disc = sub.add_parser("discover", help="Discover a robot")
    p_disc.add_argument("uri", nargs="?", help="Robot URI (e.g. mock://turtlebot4)")
    _add_robot_alias(p_disc)

    # plan
    p_plan = sub.add_parser("plan", help="Plan a task (no execution)")
    p_plan.add_argument("task", help="Task description in natural language")
    p_plan.add_argument("--robot", default="mock://turtlebot4")
    p_plan.add_argument("--provider", default="rule")
    p_plan.add_argument("--model", default=None, metavar="MODEL",
                        help=_MODEL_HELP)
    p_plan.add_argument("--simulate", action="store_true",
                        help="Validate plan in simulation before reporting")
    p_plan.add_argument("--sim-robot", default=None,
                        help="Simulation robot URI (default: same as --robot)")
    p_plan.add_argument("--real-robot", default=None,
                        help="Real robot URI for deployment after sim validation")
    p_plan.add_argument("--auto-deploy", action="store_true",
                        help="Automatically deploy to real robot if sim succeeds")
    p_plan.add_argument("--profile", default=None, metavar="PROFILE",
                        help="Compute profile (jetson-orin, raspberry-pi, workstation-gpu, cloud, cpu-only)")
    p_plan.add_argument("-v", "--verbose", action="store_true", default=argparse.SUPPRESS,
                        help="Verbose logging, including the planner's own warnings")

    # execute
    p_exec = sub.add_parser("execute", help="Plan and execute a task")
    p_exec.add_argument("task", help="Task description")
    p_exec.add_argument("--robot", default="mock://turtlebot4")
    p_exec.add_argument("--provider", default="rule")
    p_exec.add_argument("--model", default=None, metavar="MODEL",
                        help=_MODEL_HELP)
    p_exec.add_argument("--max-speed", type=float, default=1.5)
    p_exec.add_argument("--force", action="store_true", help="Execute even if low confidence")
    p_exec.add_argument("--profile", default=None, metavar="PROFILE",
                        help="Compute profile (jetson-orin, raspberry-pi, workstation-gpu, cloud, cpu-only)")
    p_exec.add_argument("-v", "--verbose", action="store_true", default=argparse.SUPPRESS,
                        help="Verbose logging, including the planner's own warnings")

    # skills
    p_skills = sub.add_parser("skills", help="List built-in skills (or export one)")
    p_skills.add_argument("--list", action="store_true", help="List all skills (the default)")
    p_skills.add_argument("--export", type=str, help="Export a skill as JSON")

    # config
    p_config = sub.add_parser(
        "config",
        help="Show or generate the Python library config (apyrobo mcp and execute do not read it)",
    )
    p_config.add_argument("--generate", action="store_true", help="Generate default config")
    p_config.add_argument("--file", type=str, help="Load and display a config file")

    # pkg — skill package management
    p_pkg = sub.add_parser("pkg", help="Skill package management")
    p_pkg.add_argument("--registry-dir", type=str, default=None,
                       help="Override registry directory")
    pkg_sub = p_pkg.add_subparsers(dest="pkg_command")

    # pkg init
    p_pkg_init = pkg_sub.add_parser("init", help="Create a new skill package")
    p_pkg_init.add_argument("name", help="Package name (lowercase, hyphenated)")
    p_pkg_init.add_argument("--version", default="0.1.0")
    p_pkg_init.add_argument("--description", default="")
    p_pkg_init.add_argument("--author", default="")
    p_pkg_init.add_argument("--directory", default=None,
                                help="Output directory (default: ./<name>)")

    # pkg pack
    p_pkg_pack = pkg_sub.add_parser("pack", help="Pack a package into .skillpkg")
    p_pkg_pack.add_argument("directory", help="Package directory")
    p_pkg_pack.add_argument("--output", default=None, help="Output .skillpkg path")

    # pkg install
    p_pkg_install = pkg_sub.add_parser("install", help="Install a package")
    p_pkg_install.add_argument("source", help="Path to .skillpkg or package directory")
    p_pkg_install.add_argument("--force", action="store_true",
                               help="Overwrite existing package")

    # pkg remove
    p_pkg_remove = pkg_sub.add_parser("remove", help="Remove an installed package")
    p_pkg_remove.add_argument("name", help="Package name")

    # pkg list
    p_pkg_list = pkg_sub.add_parser("list", help="List installed packages")
    p_pkg_list.add_argument("-v", "--verbose-list", action="store_true",
                                help="Show skills and tags")

    # pkg info
    p_pkg_info = pkg_sub.add_parser("info", help="Show package details")
    p_pkg_info.add_argument("name", help="Package name")

    # pkg search
    p_pkg_search = pkg_sub.add_parser("search", help="Search packages")
    p_pkg_search.add_argument("query", help="Search query")

    # pkg validate
    p_pkg_validate = pkg_sub.add_parser("validate", help="Validate a package directory")
    p_pkg_validate.add_argument("directory", help="Package directory")

    # connect — one-command connection test
    p_conn = sub.add_parser("connect", help="Test connection to a robot")
    p_conn.add_argument("uri", nargs="?",
                        help="Robot URI (e.g. ros2://turtlebot4, mock://test)")
    _add_robot_alias(p_conn)
    p_conn.add_argument("--verify", action="store_true",
                        help="Run full verification suite (position, battery, skills, latency, health)")
    p_conn.add_argument("--timeout", type=float, default=10.0, metavar="N",
                        help="Seconds to wait for connection (default 10)")
    p_conn.add_argument("--json", action="store_true", dest="json",
                        help="Machine-readable JSON output")

    p_conf = sub.add_parser(
        "conformance",
        help="Run the APYROBO Protocol conformance suite against an adapter or server",
    )
    p_conf.add_argument(
        "target",
        help="Adapter URI (mock://bot), WebSocket server (ws://host:8765), "
             "or spawned stdio server (stdio:'apyrobo serve')",
    )
    p_conf.add_argument("--robot", default="mock://conformance-probe",
                        help="robot_uri used in wire-protocol probes "
                             "(default: mock://conformance-probe)")
    p_conf.add_argument("--timeout", type=float, default=15.0, metavar="N",
                        help="Seconds to wait for each server response (default 15)")
    p_conf.add_argument("--json", action="store_true",
                        help="Print the machine-readable JSON report to stdout")
    p_conf.add_argument("--output", metavar="FILE",
                        help="Also write the JSON report to FILE")
    p_conf.add_argument("--strict", action="store_true",
                        help="Treat SHOULD-level warnings as failures (exit 1)")

    # doctor / diagnose — environment diagnostics
    sub.add_parser("doctor", help="Diagnose the local environment and show fix hints")
    p_diag = sub.add_parser(
        "diagnose",
        help="Full diagnostic report (optionally connects to a robot)",
    )
    p_diag.add_argument(
        "--robot", metavar="URI", default=None,
        help="Robot URI to connect to (e.g. mock://turtlebot4)",
    )
    p_diag.add_argument(
        "--out", metavar="FILE", default=None,
        help="Output path for JSON report; use '-' for stdout",
    )
    p_diag.add_argument(
        "--timeout", type=float, default=10.0, metavar="SECS",
        help="Robot connection timeout in seconds (default: 10)",
    )

    # test-skill — isolated skill test runner
    p_ts = sub.add_parser(
        "test-skill",
        help="Run a skill against a mock robot and print a test report",
    )
    p_ts.add_argument(
        "skill", metavar="SKILL",
        help=("Skill ID (e.g. navigate_to, with --params '{\"x\": 1, \"y\": 2}') "
              "or path to a .py skill file"),
    )
    p_ts.add_argument(
        "--robot", metavar="URI", default="mock://turtlebot4",
        help="Robot URI (default: mock://turtlebot4)",
    )
    p_ts.add_argument(
        "--params", metavar="JSON", default="{}",
        help="Skill parameters as a JSON object (default: {})",
    )
    p_ts.add_argument(
        "--repeat", type=int, default=1, metavar="N",
        help="Number of times to run the skill (default: 1)",
    )

    # registry — skill registry server management
    p_registry = sub.add_parser("registry", help="Manage the APYROBO skill registry server")
    registry_sub = p_registry.add_subparsers(dest="registry_command")
    p_reg_start = registry_sub.add_parser(
        "start",
        help="Start the registry server (listings are kept in memory)",
        description=(
            "Start a local skill registry. It keeps listings in memory, so "
            "they are lost when the server stops."
        ),
    )
    p_reg_start.add_argument(
        "--port", type=int, default=8080, metavar="PORT",
        help="Port to listen on (default: 8080)",
    )
    p_reg_start.add_argument(
        "--host", default="127.0.0.1", metavar="HOST",
        help="Address to listen on (default: 127.0.0.1, this machine only). "
             "The server has no login; 0.0.0.0 lets anyone on the network "
             "connect",
    )
    p_reg_start.add_argument(
        "--db", default=None, metavar="PATH",
        help=(
            "Ignored, kept so older commands still run: the registry keeps "
            "listings in memory and writes no database file"
        ),
    )
    p_reg_start.add_argument(
        "--seed", action="store_true",
        help="Preload the bundled seed index so the registry starts non-empty",
    )

    _reg_url_kwargs = dict(
        metavar="URL", default="https://registry.apyrobo.dev",
        help="Registry base URL (default: https://registry.apyrobo.dev)",
    )

    # registry search <query>
    p_reg_search = registry_sub.add_parser("search", help="Search the skill registry")
    p_reg_search.add_argument("query", nargs="?", default="", help="Search query")
    p_reg_search.add_argument("--registry-url", dest="registry_url", **_reg_url_kwargs)
    p_reg_search.add_argument("--json", action="store_true", help="Output JSON")

    # registry install <package> [--version VERSION]
    p_reg_install = registry_sub.add_parser("install", help="Install a skill package from the registry")
    p_reg_install.add_argument("package_name", help="Registry package name")
    p_reg_install.add_argument("--version", dest="package_version", default="latest",
                               help="Version to install (default: latest)")
    p_reg_install.add_argument("--dry-run", dest="dry_run", action="store_true",
                               help="Print install command without running it")
    p_reg_install.add_argument("--registry-url", dest="registry_url", **_reg_url_kwargs)

    # registry publish — with pkg.json or individual flags
    p_reg_publish = registry_sub.add_parser("publish", help="Publish a skill package to the registry")
    p_reg_publish.add_argument("--pkg-json", dest="pkg_json", metavar="FILE", default=None,
                               help="Path to package JSON metadata file")
    p_reg_publish.add_argument("--name", default=None, help="Package name")
    p_reg_publish.add_argument("--version", default=None, help="SemVer version")
    p_reg_publish.add_argument("--description", default=None, help="Package description")
    p_reg_publish.add_argument("--author", default=None, help="Author name")
    p_reg_publish.add_argument("--license", default=None, help="SPDX license identifier")
    p_reg_publish.add_argument("--download-url", dest="download_url", default=None,
                               help="URL to wheel/tarball")
    p_reg_publish.add_argument("--checksum", default=None, help="SHA-256 checksum")
    p_reg_publish.add_argument("--apyrobo-version-min", dest="apyrobo_version_min",
                               default=None, help="Minimum apyrobo version required")
    p_reg_publish.add_argument("--tags", nargs="*", default=[], help="Searchable tags")
    p_reg_publish.add_argument("--token", default=None,
                               help="Registry auth token (or APYROBO_REGISTRY_TOKEN env var)")
    p_reg_publish.add_argument("--registry-url", dest="registry_url", **_reg_url_kwargs)

    # skill — remote registry client commands
    p_skill = sub.add_parser("skill", help="Search and publish skills in the registry")
    skill_sub = p_skill.add_subparsers(dest="skill_command")

    p_skill_search = skill_sub.add_parser("search", help="Search the skill registry")
    p_skill_search.add_argument("query", help="Search term")
    p_skill_search.add_argument(
        "--registry", metavar="URL", default="http://localhost:8080",
        help="Registry base URL (default: http://localhost:8080)",
    )

    p_skill_publish = skill_sub.add_parser("publish", help="Publish a skill to the registry")
    p_skill_publish.add_argument("name", help="Package name (e.g. apyrobo-skills-myrobot)")
    p_skill_publish.add_argument("--version", required=True, help="SemVer version string")
    p_skill_publish.add_argument("--description", required=True, help="Package description")
    p_skill_publish.add_argument("--author", default="", help="Author name")
    p_skill_publish.add_argument(
        "--download-url", required=True, dest="download_url",
        help="URL to the wheel or tarball",
    )
    p_skill_publish.add_argument(
        "--token", required=True, help="Registry authentication token",
    )
    p_skill_publish.add_argument(
        "--registry", metavar="URL", default="http://localhost:8080",
        help="Registry base URL (default: http://localhost:8080)",
    )

    p_skill_compose = skill_sub.add_parser(
        "compose",
        help="Interactive REPL for chaining skills into a plan",
    )
    p_skill_compose.add_argument(
        "--robot", metavar="URI", default="mock://turtlebot4",
        help="Robot URI (default: mock://turtlebot4)",
    )
    p_skill_compose.add_argument(
        "--library", metavar="PATH", default=None,
        help="Path to a .py file with @skill-decorated skills to load",
    )

    # listen — VC-01: single-utterance voice→plan
    p_listen = sub.add_parser("listen", help="Listen for one voice command and plan from it")
    p_listen.add_argument("--robot", default="mock://turtlebot4")
    p_listen.add_argument("--provider", default="rule")
    p_listen.add_argument("--adapter", default="whisper",
                          choices=["whisper", "piper", "openai", "mock"],
                              help="Voice STT adapter backend (default: whisper). "
                                   "openai uses whisper-1, which OpenAI shuts down on "
                                   "26 February 2027; set "
                                   "APYROBO_OPENAI_STT_MODEL=gpt-transcribe, its "
                                   "replacement on the same endpoint")
    p_listen.add_argument("--model", default=None,
                              help="Speech model: Whisper size (base/small/medium/large) "
                                   "or a Piper model path. Not the LLM: with an alias "
                                   "such as --provider claude, planning uses that "
                                   "alias's default model")

    # serve — orchestration server
    p_serve = sub.add_parser("serve", help="Start an orchestration server (stdio or websocket)")
    p_serve.add_argument("--robot", default="mock://turtlebot4", metavar="URI",
                         help="Robot URI (default: mock://turtlebot4)")
    p_serve.add_argument("--provider", default="rule",
                         help="LLM provider (default: rule)")
    p_serve.add_argument("--profile", default=None, metavar="PROFILE",
                         help="Compute profile to apply")
    p_serve.add_argument(
        "--transport", default="stdio", choices=["stdio", "websocket", "slack"],
        help="Transport layer: 'stdio' (default), 'websocket', or 'slack'",
    )
    p_serve.add_argument(
        "--execute", action="store_true",
        help="Execute each planned task on the robot, through the safety "
             "enforcer, before responding (outcome reported in "
             "metadata.execution; default: plan only)",
    )
    p_serve.add_argument(
        "--max-speed", dest="max_speed", type=float, default=1.5, metavar="M_S",
        help="Speed limit for --execute, in m/s (default: 1.5)",
    )
    p_serve.add_argument(
        "--ws-port", dest="ws_port", type=int, default=8765, metavar="PORT",
        help="WebSocket port when --transport websocket is used (default: 8765)",
    )
    p_serve.add_argument(
        "--ws-host", dest="ws_host", default="127.0.0.1", metavar="HOST",
        help="Address the WebSocket server listens on (default: 127.0.0.1, "
             "this machine only). The server has no authentication, so "
             "0.0.0.0 lets anyone on the network send tasks",
    )
    p_serve.add_argument(
        "--slack-port", dest="slack_port", type=int, default=3000, metavar="PORT",
        help="HTTP port for Slack adapter when not using Socket Mode (default: 3000)",
    )
    p_serve.add_argument(
        "--slack-command", dest="slack_command", default="/apyrobo", metavar="CMD",
        help="Slash command to register with the Slack adapter (default: /apyrobo)",
    )

    # mcp — MCP server for AI clients
    p_mcp = sub.add_parser(
        "mcp",
        help="Serve the robot to an MCP client (Claude, Cursor, …) through the safety enforcer",
    )
    p_mcp.add_argument("--robot", default="mock://turtlebot4", metavar="URI",
                       help="Robot URI (default: mock://turtlebot4)")
    p_mcp.add_argument("--policy", default=None, choices=["default", "strict"],
                       help="Base safety policy (default: the policy file's base, else default)")
    p_mcp.add_argument("--policy-file", dest="policy_file", default=None, metavar="PATH",
                       help="JSON or YAML safety policy (name, base, max_speed, "
                            "max_angular_speed, no_go_zones, allowed_areas, places); "
                            "command-line flags override it")
    p_mcp.add_argument("--max-speed", dest="max_speed", type=float, default=None,
                       metavar="M_S", help="Override the policy speed limit (m/s)")
    p_mcp.add_argument("--no-go", dest="no_go", action="append", default=None,
                       metavar="X_MIN,Y_MIN,X_MAX,Y_MAX",
                       help="Add a rectangular no-go zone in metres (repeatable)")
    p_mcp.add_argument("--allow-area", dest="allow_area", action="append", default=None,
                       metavar="X_MIN,Y_MIN,X_MAX,Y_MAX",
                       help="Add a rectangle move targets may be in; with any set, targets "
                            "outside all of them are refused (repeatable)")
    p_mcp.add_argument("--confirm-moves", dest="confirm_moves", action="store_true",
                       help="Ask the user to confirm every motion command (MCP elicitation); "
                            "clients without form elicitation get motion refused")
    p_mcp.add_argument("--audit-log", dest="audit_log", default=None, metavar="PATH",
                       help="Append one JSON line per motion decision to PATH; if a line "
                            "cannot be written, motion is refused")
    p_mcp.add_argument("--max-move-seconds", dest="max_move_seconds", type=float, default=None,
                       metavar="N",
                       help="Stop a move_to, rotate or execute_task still running after N "
                            "seconds and report it like a stop (default: no limit)")
    p_mcp.add_argument("--check-zones-during-move", dest="check_zones_during_move",
                       action="store_true",
                       help="Also stop a move if the position the robot reports enters a "
                            "no-go zone or leaves the allowed areas while it drives "
                            "(odometry, not sensors; default: off)")
    p_mcp.add_argument("--watchdog-interval", dest="watchdog_interval", type=float,
                       default=None, metavar="SECONDS",
                       help="How often the watchdog and the drive-time zone check look at "
                            "the robot's position during a move, 0.2 to 10 (default: 2)")
    p_mcp.add_argument("--provider", default="rule",
                       help="Planner for plan_task/execute_task (default: rule, no API key)")
    mcp_sub = p_mcp.add_subparsers(dest="mcp_command")
    p_mcp_config = mcp_sub.add_parser(
        "config",
        help="Print a ready-to-paste config for an MCP client (writes nothing)",
    )
    p_mcp_config.add_argument("client",
                              choices=["claude-desktop", "cursor", "claude-code", "vscode",
                                       "codex", "gemini", "antigravity", "cline", "windsurf",
                                       "zed", "lmstudio", "goose"])
    p_mcp_config.add_argument("--launcher", default="auto", choices=["auto", "uvx", "apyrobo"],
                              help="Start the server with uvx (from git) or the installed "
                                   "apyrobo (default: uvx if found, else apyrobo)")
    p_mcp_config.add_argument("--name", default="apyrobo", help="Server name in the client")
    p_mcp_config.add_argument("--robot", dest="cfg_robot", default=None, metavar="URI",
                              help="Robot URI the server will drive (default: mock://turtlebot4)")
    p_mcp_config.add_argument("--policy", dest="cfg_policy", default=None,
                              choices=["default", "strict"],
                              help="Base safety policy (default: the policy file's base, "
                                   "else default)")
    p_mcp_config.add_argument("--policy-file", dest="cfg_policy_file", default=None,
                              metavar="PATH",
                              help="JSON or YAML safety policy; command-line flags override it")
    p_mcp_config.add_argument("--max-speed", dest="cfg_max_speed", type=float, default=None,
                              metavar="M_S",
                              help="Override the policy speed limit (m/s)")
    p_mcp_config.add_argument("--no-go", dest="cfg_no_go", action="append", default=None,
                              metavar="X_MIN,Y_MIN,X_MAX,Y_MAX",
                              help="Add a rectangular no-go zone in metres (repeatable)")
    p_mcp_config.add_argument("--allow-area", dest="cfg_allow_area", action="append",
                              default=None, metavar="X_MIN,Y_MIN,X_MAX,Y_MAX",
                              help="Add a rectangle move targets may be in (repeatable)")
    p_mcp_config.add_argument("--confirm-moves", dest="cfg_confirm_moves", action="store_true",
                              help="Ask the user to confirm every motion command")
    p_mcp_config.add_argument("--audit-log", dest="cfg_audit_log", default=None, metavar="PATH",
                              help="Append one JSON line per motion decision to PATH")
    p_mcp_config.add_argument("--max-move-seconds", dest="cfg_max_move_seconds", type=float,
                              default=None, metavar="N",
                              help="Stop a move still running after N seconds (default: no limit)")
    p_mcp_config.add_argument("--check-zones-during-move", dest="cfg_check_zones_during_move",
                              action="store_true",
                              help="Also stop a move if the reported position enters a no-go "
                                   "zone or leaves the allowed areas while it drives")
    p_mcp_config.add_argument("--watchdog-interval", dest="cfg_watchdog_interval", type=float,
                              default=None, metavar="SECONDS",
                              help="How often a move's position is checked, 0.2 to 10 "
                                   "(default: 2)")
    p_mcp_config.add_argument("--provider", dest="cfg_provider", default=None,
                              metavar="PROVIDER",
                              help="Planner for plan_task/execute_task (default: rule)")
    p_mcp_config.add_argument("--ssh", dest="cfg_ssh", default=None, metavar="USER@HOST",
                              help="Start the server on this machine over ssh "
                                   "(key-based login required)")
    p_mcp_config.add_argument("--ssh-setup", dest="cfg_ssh_setup", default=None, metavar="PATH",
                              help="Script on that machine to source first, "
                                   "e.g. /opt/ros/jazzy/setup.bash")
    p_mcp_selftest = mcp_sub.add_parser(
        "selftest",
        help="Check your install and safety policy on mock:// (moves no robot)",
    )
    p_mcp_selftest.add_argument("--robot", dest="st_robot", default=None, metavar="URI",
                                help="Must be a mock:// URI; anything else is refused")
    p_mcp_selftest.add_argument("--policy", dest="st_policy", default=None,
                                choices=["default", "strict"],
                                help="Base safety policy (default: the policy file's base, "
                                     "else default)")
    p_mcp_selftest.add_argument("--policy-file", dest="st_policy_file", default=None,
                                metavar="PATH",
                                help="JSON or YAML safety policy; command-line flags override it")
    p_mcp_selftest.add_argument("--max-speed", dest="st_max_speed", type=float, default=None,
                                metavar="M_S",
                                help="Override the policy speed limit (m/s)")
    p_mcp_selftest.add_argument("--no-go", dest="st_no_go", action="append", default=None,
                                metavar="X_MIN,Y_MIN,X_MAX,Y_MAX",
                                help="Add a rectangular no-go zone in metres (repeatable)")
    p_mcp_selftest.add_argument("--allow-area", dest="st_allow_area", action="append",
                                default=None, metavar="X_MIN,Y_MIN,X_MAX,Y_MAX",
                                help="Add a rectangle move targets may be in (repeatable)")
    p_mcp_selftest.add_argument("--confirm-moves", dest="st_confirm_moves", action="store_true",
                                help="Say you will run the server with --confirm-moves; "
                                     "not exercised here, it needs a client that can ask you")
    p_mcp_selftest.add_argument("--audit-log", dest="st_audit_log", default=None,
                                metavar="PATH",
                                help="Check the server could open this audit log; "
                                     "nothing is written to it")
    p_mcp_selftest.add_argument("--max-move-seconds", dest="st_max_move_seconds", type=float,
                                default=None, metavar="N",
                                help="Check the server would accept this move time limit; "
                                     "not exercised here")
    p_mcp_selftest.add_argument("--check-zones-during-move",
                                dest="st_check_zones_during_move", action="store_true",
                                help="Say you will run the server with the drive-time zone "
                                     "check; not exercised here")
    p_mcp_selftest.add_argument("--watchdog-interval", dest="st_watchdog_interval", type=float,
                                default=None, metavar="SECONDS",
                                help="Check the server would accept this interval, 0.2 to 10; "
                                     "not exercised here")
    p_mcp_selftest.add_argument("--provider", dest="st_provider", default=None,
                                metavar="PROVIDER",
                                help="Check the server could start with this planner; "
                                     "the checks themselves plan with rule")
    p_mcp_keepout = mcp_sub.add_parser(
        "keepout",
        help="Write a Nav2 keepout mask from your no-go zones and print the config (experimental)",
    )
    p_mcp_keepout.add_argument("--policy-file", dest="ko_policy_file", default=None,
                               metavar="PATH",
                               help="JSON or YAML safety policy; its no_go_zones are drawn")
    p_mcp_keepout.add_argument("--no-go", dest="ko_no_go", action="append", default=None,
                               metavar="X_MIN,Y_MIN,X_MAX,Y_MAX",
                               help="Add a rectangular no-go zone in metres (repeatable)")
    p_mcp_keepout.add_argument("--resolution", dest="ko_resolution", type=float, default=0.05,
                               metavar="M", help="Metres per pixel (default: 0.05)")
    p_mcp_keepout.add_argument("--out", dest="ko_out", default=".", metavar="DIR",
                               help="Folder for keepout_mask.pgm and .yaml (default: here)")
    p_mcp_audit = mcp_sub.add_parser("audit", help="Check an --audit-log file")
    audit_sub = p_mcp_audit.add_subparsers(dest="audit_command")
    p_mcp_audit_verify = audit_sub.add_parser(
        "verify",
        help="Check the log's hash chain and list moves whose outcome was not observed",
    )
    p_mcp_audit_verify.add_argument("audit_path", metavar="PATH",
                                    help="The file given to --audit-log")

    # profiles
    p_profiles = sub.add_parser("profiles", help="List or inspect compute profiles")
    profiles_sub = p_profiles.add_subparsers(dest="profiles_command")
    # The subcommands' --json default to SUPPRESS so 'apyrobo profiles --json
    # show NAME' keeps the flag given before the subcommand.
    p_profiles_list = profiles_sub.add_parser("list", help="List the profiles (the default)")
    p_profiles_list.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                                 help="Output as JSON")
    p_profiles_show = profiles_sub.add_parser("show", help="Show details for a profile")
    p_profiles_show.add_argument("profile_name", help="Profile name")
    p_profiles_show.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                                 help="Output as JSON")
    p_profiles_detect = profiles_sub.add_parser("detect",
                                                 help="Auto-detect the best profile for this machine")
    p_profiles_detect.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                                   help="Output as JSON")
    p_profiles.add_argument("--json", action="store_true", help="Output as JSON")

    # policy — natural language safety policies
    _db_help = f"Path to policy database (default: {_DEFAULT_POLICY_DB})"
    p_policy = sub.add_parser("policy", help="Manage natural language safety policies")
    policy_sub = p_policy.add_subparsers(dest="policy_command")

    p_pol_add = policy_sub.add_parser("add", help="Add a natural language safety policy")
    p_pol_add.add_argument("description", help="Natural language safety rule")
    p_pol_add.add_argument("--severity", choices=["hard", "soft"], default="hard",
                           help="Label stored with the policy (default: hard); "
                                "'apyrobo policy check' reports both the same "
                                "way and nothing blocks motion on it")
    p_pol_add.add_argument("--db", default=_DEFAULT_POLICY_DB, help=_db_help)
    p_pol_add.add_argument("--json", action="store_true", help="Output policy JSON")

    p_pol_list = policy_sub.add_parser("list", help="List safety policies")
    p_pol_list.add_argument("--all", action="store_true", help="Include inactive policies")
    p_pol_list.add_argument("--db", default=_DEFAULT_POLICY_DB, help=_db_help)
    p_pol_list.add_argument("--json", action="store_true", help="Output JSON")

    p_pol_remove = policy_sub.add_parser("remove", help="Remove a safety policy by ID")
    p_pol_remove.add_argument("policy_id", help="Policy ID to remove")
    p_pol_remove.add_argument("--db", default=_DEFAULT_POLICY_DB, help=_db_help)

    p_pol_check = policy_sub.add_parser("check", help="Check an action against active policies")
    p_pol_check.add_argument("action", help="Action description to check")
    p_pol_check.add_argument("--db", default=_DEFAULT_POLICY_DB, help=_db_help)
    p_pol_check.add_argument("--json", action="store_true", help="Output JSON")

    # dashboard — live HTMX robot dashboard
    p_dash = sub.add_parser("dashboard", help="Start the live HTMX robot dashboard")
    p_dash.add_argument("--robot", default="mock://turtlebot4", metavar="URI",
                        help="Robot URI (default: mock://turtlebot4)")
    p_dash.add_argument("--port", type=int, default=8000, metavar="PORT",
                        help="Port to listen on (default: 8000)")
    p_dash.add_argument("--host", default="127.0.0.1", metavar="HOST",
                        help="Address to listen on (default: 127.0.0.1, this "
                             "machine only). The dashboard has no login; "
                             "0.0.0.0 lets anyone on the network see it")
    p_dash.add_argument("--audit-log", default=None, metavar="PATH",
                        help="Show the newest motion decisions from the file a "
                             "running 'apyrobo mcp --audit-log PATH' writes; "
                             "the file is only read")

    # init — project scaffold
    p_init = sub.add_parser(
        "init", help="Scaffold a pip-installable skill package or capability adapter"
    )
    p_init.add_argument("name", help="Robot/platform name (e.g. 'my-robot')")
    p_init.add_argument("--adapter", action="store_true",
                        help="Scaffold a capability adapter (URI scheme <name>://…) "
                             "instead of a skill package")
    p_init.add_argument("--description", default="", help="One-line package description")
    p_init.add_argument("--author", default="", help="Author name")
    p_init.add_argument("--directory", default=None,
                        help="Output directory (default: ./<name>)")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing directory")

    # shell — interactive REPL
    p_shell = sub.add_parser("shell", help="Interactive Python REPL with robot and skills loaded")
    p_shell.add_argument("--robot", default="mock://turtlebot4", metavar="URI",
                         help="Robot URI (default: mock://turtlebot4)")
    p_shell.add_argument("--provider", default="rule",
                         help="LLM provider (default: rule)")
    p_shell.add_argument("--max-speed", dest="max_speed", type=float, default=1.5,
                         metavar="M_S",
                         help="Speed limit for robot, in m/s (default: 1.5)")

    # tutorial — guided walkthrough
    p_tutorial = sub.add_parser("tutorial", help="Interactive guided tutorial (mock mode, no hardware needed)")
    p_tutorial.add_argument("--non-interactive", action="store_true",
                                help="Run all steps without pausing for input")

    # voice — VC-01
    p_voice = sub.add_parser("voice", help="Interactive voice control")
    p_voice.add_argument("--robot", default="mock://turtlebot4")
    p_voice.add_argument("--provider", default="rule")
    p_voice.add_argument("--adapter", default="mock",
                         choices=["whisper", "openai", "mock"],
                         help="Voice adapter backend. openai speaks with tts-1 and "
                              "listens with whisper-1, which OpenAI shuts down on "
                              "6 January 2027 and 26 February 2027. "
                              "APYROBO_OPENAI_TTS_MODEL sets the speech model "
                              "until then (OpenAI names none after 6 January); "
                              "for listening set "
                              "APYROBO_OPENAI_STT_MODEL=gpt-transcribe")
    p_voice.add_argument("--listen", action="store_true",
                         help="Start interactive voice demo")
    p_voice.add_argument("--max-turns", type=int, default=None,
                         help="Maximum conversation turns")

    args = parser.parse_args(_bind_rectangle_values(sys.argv[1:]))
    if args.command in ("discover", "connect"):
        _resolve_robot_alias(p_disc if args.command == "discover" else p_conn, args)

    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        short_handler = logging.StreamHandler()  # stderr, as before
        short_handler.setFormatter(_ShortLogFormatter())
        logging.basicConfig(level=logging.WARNING, handlers=[short_handler])

    if args.command is None:
        parser.print_help()
        return

    # Store pkg parser reference for cmd_pkg help
    global _p_pkg
    _p_pkg = p_pkg

    commands = {
        "discover": cmd_discover,
        "plan": cmd_plan,
        "execute": cmd_execute,
        "skills": cmd_skills,
        "config": cmd_config,
        "pkg": cmd_pkg,
        "connect": cmd_connect,
        "conformance": cmd_conformance,
        "doctor": cmd_doctor,
        "diagnose": cmd_diagnose,
        "test-skill": cmd_test_skill,
        "registry": _cmd_registry_dispatch,
        "skill": _cmd_skill_dispatch,
        "listen": cmd_listen,
        "voice": cmd_voice,
        "profiles": cmd_profiles,
        "serve": cmd_serve,
        "mcp": cmd_mcp,
        "init": cmd_init,
        "shell": cmd_shell,
        "tutorial": cmd_tutorial,
        "dashboard": cmd_dashboard,
        "policy": cmd_policy,
    }
    commands[args.command](args)


def _cmd_registry_dispatch(args: argparse.Namespace) -> None:
    sub = getattr(args, "registry_command", None)
    if sub == "start":
        cmd_registry_start(args)
    elif sub in ("search", "install", "publish"):
        cmd_registry(args)
    else:
        print("Usage: apyrobo registry <start|search|install|publish>", file=sys.stderr)
        sys.exit(1)


def _cmd_skill_dispatch(args: argparse.Namespace) -> None:
    sub = getattr(args, "skill_command", None)
    if sub == "search":
        cmd_skill_search(args)
    elif sub == "publish":
        cmd_skill_publish(args)
    elif sub == "compose":
        cmd_skill_compose(args)
    else:
        print("Usage: apyrobo skill <search|publish|compose>", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
