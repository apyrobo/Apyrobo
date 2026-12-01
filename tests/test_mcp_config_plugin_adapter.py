"""apyrobo mcp config for a robot on a third-party adapter scheme.

``apyrobo init --adapter my-arm`` makes a package whose ``my-arm://`` scheme
is found through an ``apyrobo.adapters`` entry point of the install it is in.
The default config started the server with ``uvx --from git+…``, a fresh
environment with apyrobo alone, so the server stopped at start with "No
adapter registered for scheme 'my-arm'".
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from apyrobo import mcp_clients


def _ep(name: str, value: str, dist: str | None):
    return SimpleNamespace(name=name, value=value,
                           dist=SimpleNamespace(name=dist) if dist else None)


@pytest.fixture
def plugin(monkeypatch):
    eps = [_ep("my-arm", "apyrobo_adapter_my_arm:MyArmAdapter", "apyrobo-adapter-my-arm")]
    monkeypatch.setattr("importlib.metadata.entry_points", lambda group=None: eps)
    return eps


def _which(found):
    return lambda name: found.get(name)


BOTH = {"uvx": "/opt/bin/uvx", "apyrobo": "/venv/bin/apyrobo"}


def test_auto_starts_the_installed_apyrobo_for_a_plugin_scheme(plugin):
    launch = mcp_clients.resolve_launch(["--robot", "my-arm://test"], "auto", _which(BOTH))
    assert launch.command.endswith("apyrobo")
    assert launch.args == ["mcp", "--robot", "my-arm://test"]
    assert "apyrobo-adapter-my-arm" in launch.note
    assert "this install's apyrobo" in launch.note


def test_explicit_uvx_keeps_uvx_and_says_what_is_missing(plugin):
    launch = mcp_clients.resolve_launch(["--robot", "my-arm://test"], "uvx", _which(BOTH))
    assert launch.command.endswith("uvx")
    assert "--with" in launch.note and "apyrobo-adapter-my-arm" in launch.note
    assert "--launcher apyrobo" in launch.note


def test_explicit_uvx_not_on_path_keeps_both_notes(plugin):
    launch = mcp_clients.resolve_launch(["--robot", "my-arm://test"], "uvx",
                                        _which({"apyrobo": "/venv/bin/apyrobo"}))
    assert launch.command == "uvx"
    assert "bare name 'uvx'" in launch.note and "apyrobo-adapter-my-arm" in launch.note


def test_auto_without_an_installed_apyrobo_still_uses_uvx(plugin):
    launch = mcp_clients.resolve_launch(["--robot", "my-arm://test"], "auto",
                                        _which({"uvx": "/opt/bin/uvx"}))
    assert launch.command.endswith("uvx")
    assert launch.note is None


@pytest.mark.parametrize("robot", ["mock://turtlebot4", "ros2://tb4", "other://x"])
def test_first_party_and_unknown_schemes_keep_uvx(plugin, robot):
    launch = mcp_clients.resolve_launch(["--robot", robot], "auto", _which(BOTH))
    assert launch.command.endswith("uvx")
    assert launch.note is None


def test_no_robot_flag_keeps_uvx(plugin):
    launch = mcp_clients.resolve_launch(["--max-speed", "0.5"], "auto", _which(BOTH))
    assert launch.command.endswith("uvx")


def test_an_entry_point_from_apyrobo_itself_is_not_a_plugin(monkeypatch):
    eps = [_ep("mock", "apyrobo.adapters:MockAdapter", "apyrobo")]
    monkeypatch.setattr("importlib.metadata.entry_points", lambda group=None: eps)
    assert mcp_clients._plugin_adapter(["--robot", "mock://x"]) is None


def test_package_name_falls_back_to_the_module(monkeypatch):
    eps = [_ep("my-arm", "apyrobo_adapter_my_arm:MyArmAdapter", None)]
    monkeypatch.setattr("importlib.metadata.entry_points", lambda group=None: eps)
    assert mcp_clients._plugin_adapter(["--robot", "my-arm://x"]) == (
        "my-arm", "apyrobo_adapter_my_arm")


def test_main_prints_the_note(plugin, monkeypatch):
    import io

    from apyrobo.core import adapters

    registry = dict(adapters._ADAPTER_REGISTRY)
    monkeypatch.setattr(adapters, "_ADAPTER_REGISTRY", registry)
    plugin[0].load = lambda: registry["mock"]
    args = SimpleNamespace(client="claude-code", launcher="auto", name="apyrobo",
                           cfg_robot="my-arm://test", cfg_policy=None,
                           cfg_policy_file=None, cfg_max_speed=None, cfg_no_go=None)
    stdout, stderr = io.StringIO(), io.StringIO()
    code = mcp_clients.main(args, stdout=stdout, stderr=stderr, which=_which(BOTH))
    out, err = stdout.getvalue(), stderr.getvalue()
    assert code == 0, err
    assert "/venv/bin/apyrobo mcp --robot my-arm://test" in out
    assert "apyrobo-adapter-my-arm" in err
