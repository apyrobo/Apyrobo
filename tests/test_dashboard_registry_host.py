"""apyrobo dashboard and apyrobo registry start listen on this machine only by default.

Both used to bind 0.0.0.0 (every interface) with no login, and the dashboard's
start line said http://localhost even then. They now bind 127.0.0.1 unless
--host says otherwise, name the real address, and warn when that address
accepts connections from other machines.
"""
from __future__ import annotations

import inspect
import shlex
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import apyrobo.dashboard as dashboard_mod
from apyrobo import cli

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def fake_uvicorn():
    fake = MagicMock()
    with patch.dict("sys.modules", {"uvicorn": fake, "fastapi": MagicMock()}):
        yield fake


@pytest.fixture
def run_dashboard(monkeypatch, fake_uvicorn):
    fake_dash = MagicMock()
    monkeypatch.setattr(dashboard_mod, "RobotDashboard", fake_dash)

    def _run(*extra: str) -> dict:
        monkeypatch.setattr(
            sys, "argv",
            ["apyrobo", "dashboard", "--port", "8123", "--robot", "mock://turtlebot4", *extra],
        )
        cli.main()
        fake_uvicorn.run.assert_called_once()
        return fake_uvicorn.run.call_args.kwargs

    return _run


@pytest.fixture
def run_registry(monkeypatch, fake_uvicorn):
    fake_server = MagicMock()
    fake_server.create_app.return_value = MagicMock()
    monkeypatch.setitem(sys.modules, "apyrobo.registry.server", fake_server)

    def _run(*extra: str) -> dict:
        monkeypatch.setattr(sys, "argv", ["apyrobo", "registry", "start", "--port", "8124", *extra])
        cli.main()
        fake_uvicorn.run.assert_called_once()
        return fake_uvicorn.run.call_args.kwargs

    return _run


def test_dashboard_default_binds_loopback_only(run_dashboard, capsys) -> None:
    kwargs = run_dashboard()
    assert kwargs["host"] == "127.0.0.1"
    captured = capsys.readouterr()
    assert "Dashboard starting on http://127.0.0.1:8123" in captured.out
    assert "warning" not in captured.err


def test_dashboard_all_interfaces_names_real_host_and_warns(run_dashboard, capsys) -> None:
    kwargs = run_dashboard("--host", "0.0.0.0")
    assert kwargs["host"] == "0.0.0.0"
    captured = capsys.readouterr()
    assert "Dashboard starting on http://0.0.0.0:8123" in captured.out
    assert "http://localhost" not in captured.out
    assert "warning: --host 0.0.0.0" in captured.err
    assert "no login" in captured.err
    assert "port 8123 can see the robot's status and safety events" in captured.err


@pytest.mark.parametrize("host", ["localhost", "::1"])
def test_dashboard_other_loopback_names_do_not_warn(run_dashboard, capsys, host) -> None:
    assert run_dashboard("--host", host)["host"] == host
    assert "warning" not in capsys.readouterr().err


def test_registry_default_binds_loopback_only(run_registry, capsys) -> None:
    kwargs = run_registry()
    assert kwargs["host"] == "127.0.0.1"
    captured = capsys.readouterr()
    assert "registry on http://127.0.0.1:8124" in captured.out
    assert "warning" not in captured.err


def test_registry_all_interfaces_warns(run_registry, capsys) -> None:
    assert run_registry("--host", "0.0.0.0")["host"] == "0.0.0.0"
    err = capsys.readouterr().err
    assert "warning: --host 0.0.0.0" in err
    assert (
        "port 8124 can read listings, and publish them unless APYROBO_REGISTRY_TOKEN is set"
    ) in err


@pytest.mark.parametrize("argv", [["dashboard", "--help"], ["registry", "start", "--help"]])
def test_help_names_the_default(monkeypatch, capsys, argv) -> None:
    monkeypatch.setattr(sys, "argv", ["apyrobo", *argv])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "default: 127.0.0.1" in out
    assert "0.0.0.0" not in out.split("default:")[1].split(")")[0]


def test_embedded_dashboard_start_defaults_to_loopback() -> None:
    default = inspect.signature(dashboard_mod.Dashboard.start).parameters["host"].default
    assert default == "127.0.0.1"


def test_docker_demo_dashboard_still_listens_inside_its_container() -> None:
    # In a container 127.0.0.1 is the container's own loopback, so the
    # published port 8000 only reaches the dashboard if it binds all interfaces.
    compose = (ROOT / "docker" / "docker-compose-demo.yml").read_text()
    line = next(line for line in compose.splitlines() if "apyrobo dashboard" in line)
    args = shlex.split(line.strip().rstrip('"'))
    assert args[args.index("--host") + 1] == "0.0.0.0"
