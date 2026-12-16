"""apyrobo mcp config --robot vda5050://... prints a config whose server starts.

The printed uvx command installed plain apyrobo, without the package the
vda5050:// and mujoco:// adapters need, so the server stopped at start with a
"pip install" hint that a uvx user cannot act on.
"""
from __future__ import annotations

import io
import json
import re
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

from apyrobo import mcp_clients
from apyrobo.mcp_clients import CLIENTS, GIT_SOURCE, ROBOT_EXTRAS

ROBOTS = [("vda5050://AGV-1", "vda5050"), ("mujoco://tb3", "mujoco")]


def _args(client, **kw):
    base = dict(client=client, launcher="auto", name="apyrobo", cfg_robot=None,
                cfg_policy=None, cfg_policy_file=None, cfg_max_speed=None, cfg_no_go=None)
    base.update(kw)
    return SimpleNamespace(**base)


def _run(args, found):
    out, err = io.StringIO(), io.StringIO()
    code = mcp_clients.main(args, stdout=out, stderr=err, which=lambda n: found.get(n))
    return code, out.getvalue(), err.getvalue()


@pytest.fixture
def uvx(tmp_path):
    path = tmp_path / "uvx"
    path.write_text("")
    return {"uvx": str(path)}


@pytest.fixture
def before_pypi(monkeypatch):
    monkeypatch.setattr(mcp_clients, "__version__", "4.1.0")
    monkeypatch.setattr(mcp_clients, "installed_git_commit", lambda: None)


@pytest.fixture
def on_pypi(monkeypatch):
    monkeypatch.setattr(mcp_clients, "__version__", "4.2.0")


@pytest.fixture
def own_install(monkeypatch, tmp_path):
    own = (tmp_path / "apyrobo").resolve()
    own.write_text("#!/bin/sh\n")
    own.chmod(0o755)
    monkeypatch.setattr(mcp_clients, "_own_script", lambda name="apyrobo": str(own))
    return {"apyrobo": str(own)}


def _without(monkeypatch, module):
    real = mcp_clients.importlib.util.find_spec
    monkeypatch.setattr(mcp_clients.importlib.util, "find_spec",
                        lambda name, *a: None if name == module else real(name, *a))


@pytest.mark.parametrize("client", CLIENTS)
@pytest.mark.parametrize("robot,extra", ROBOTS)
def test_every_client_gets_the_extra_from_github(before_pypi, uvx, client, robot, extra):
    code, out, _ = _run(_args(client, cfg_robot=robot), uvx)
    assert code == 0
    assert f"apyrobo[{extra}] @ {GIT_SOURCE}" in out


@pytest.mark.parametrize("robot,extra", ROBOTS)
def test_the_extra_from_pypi(on_pypi, uvx, robot, extra):
    code, out, _ = _run(_args("cursor", cfg_robot=robot), uvx)
    assert code == 0
    assert json.loads(out)["mcpServers"]["apyrobo"]["args"] == [
        "--from", f"apyrobo[{extra}]", "apyrobo", "mcp", "--robot", robot]


def test_a_pinned_commit_is_kept():
    flags = mcp_clients.server_args(robot="vda5050://AGV-1")
    assert mcp_clients._uvx_source("4.1.0", flags, commit="abc1234") == [
        "--from", f"apyrobo[vda5050] @ {GIT_SOURCE}@abc1234"]


@pytest.mark.parametrize("robot,extra", ROBOTS)
def test_combined_with_the_llm_extra(before_pypi, robot, extra):
    flags = mcp_clients.server_args(robot=robot, provider="llm")
    assert mcp_clients._uvx_source(flags=flags) == [
        "--from", f"apyrobo[llm,{extra}] @ {GIT_SOURCE}"]


@pytest.mark.parametrize("robot", [None, "mock://tb4", "ros2://tb4", "gazebo://tb3", "mqtt://r"])
def test_other_robots_keep_the_plain_source(before_pypi, uvx, robot):
    flags = mcp_clients.server_args(robot=robot)
    assert mcp_clients._uvx_source(flags=flags) == ["--from", GIT_SOURCE]
    _, _, err = _run(_args("cursor", cfg_robot=robot), uvx)
    assert "pip install" not in err


def test_ssh_with_uvx_adds_the_extra_on_the_robot(before_pypi):
    code, out, err = _run(_args("claude-code", cfg_robot="vda5050://AGV-1", launcher="uvx",
                                cfg_ssh="me@robot"), {})
    assert code == 0
    remote = shlex.split(shlex.split(out.strip())[-1])
    assert remote[:3] == ["uvx", "--from", f"apyrobo[vda5050] @ {GIT_SOURCE}"]
    assert "pip install" not in err


def test_ssh_without_uvx_says_what_the_robot_needs():
    code, out, err = _run(_args("cursor", cfg_robot="vda5050://AGV-1", provider="llm",
                                cfg_ssh="me@robot"), {})
    assert code == 0
    assert "[vda5050]" not in out
    assert "pip install 'apyrobo[llm,vda5050]'" in err and "paho-mqtt" in err


@pytest.mark.parametrize("robot,extra", ROBOTS)
def test_own_install_without_the_package_is_refused(monkeypatch, own_install, robot, extra):
    _without(monkeypatch, ROBOT_EXTRAS[extra][2])
    code, out, err = _run(_args("cursor", cfg_robot=robot, launcher="apyrobo"), own_install)
    assert code == 1
    assert out == ""
    assert f"pip install 'apyrobo[{extra}]'" in err


@pytest.mark.parametrize("robot,extra", ROBOTS)
def test_own_install_with_the_package_is_accepted(monkeypatch, own_install, robot, extra):
    monkeypatch.setattr(mcp_clients.importlib.util, "find_spec", lambda name, *a: object())
    code, out, err = _run(_args("cursor", cfg_robot=robot, launcher="apyrobo"), own_install)
    assert code == 0
    assert json.loads(out)["mcpServers"]["apyrobo"]["args"] == ["mcp", "--robot", robot]
    assert "pip install" not in err


def test_another_apyrobo_on_path_gets_a_hint(monkeypatch, tmp_path):
    other = tmp_path / "apyrobo"
    other.write_text("")
    monkeypatch.setattr(mcp_clients, "_own_script", lambda name="apyrobo": None)
    code, _, err = _run(_args("cursor", cfg_robot="mujoco://tb3", launcher="apyrobo"),
                        {"apyrobo": str(other)})
    assert code == 0
    assert "pip install 'apyrobo[mujoco]'" in err


def test_the_extras_exist_and_bring_the_package():
    text = (Path(__file__).parent.parent / "pyproject.toml").read_text(encoding="utf-8")
    for extra, package, _ in ROBOT_EXTRAS.values():
        assert re.search(rf'^{extra} = \[\s*"{package}[>=]', text, re.MULTILINE), extra
