"""apyrobo serve --transport websocket listens on this machine only by default.

The WebSocket server has no authentication. It used to bind 0.0.0.0, so with
--execute anyone on the same network could send it tasks that drive the robot.
It now binds 127.0.0.1 unless --ws-host says otherwise, and warns when the
address it is given accepts connections from other machines.
"""
from __future__ import annotations

import shlex
import sys
from pathlib import Path

import pytest

import apyrobo.orchestration as orchestration
from apyrobo import cli

ROOT = Path(__file__).resolve().parent.parent


class _FakeWebSocketAdapter:
    created: list[dict] = []

    def __init__(self, host: str = "0.0.0.0", port: int = 8765) -> None:
        _FakeWebSocketAdapter.created.append({"host": host, "port": port})


class _FakeServer:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def run(self) -> None:
        return None


@pytest.fixture
def run_serve(monkeypatch):
    _FakeWebSocketAdapter.created = []
    monkeypatch.setattr(orchestration, "WebSocketOrchestrationAdapter", _FakeWebSocketAdapter)
    monkeypatch.setattr(orchestration, "OrchestrationServer", _FakeServer)

    def _run(*extra: str) -> None:
        monkeypatch.setattr(
            sys, "argv",
            ["apyrobo", "serve", "--transport", "websocket", "--ws-port", "9876", *extra],
        )
        cli.main()
        assert len(_FakeWebSocketAdapter.created) == 1
        return _FakeWebSocketAdapter.created[0]

    return _run


def test_default_binds_loopback_only(run_serve, capsys) -> None:
    created = run_serve()
    assert created == {"host": "127.0.0.1", "port": 9876}
    err = capsys.readouterr().err
    assert "host=127.0.0.1 port=9876" in err
    assert "warning" not in err


def test_default_with_execute_binds_loopback_only(run_serve, capsys) -> None:
    created = run_serve("--execute")
    assert created["host"] == "127.0.0.1"
    assert "warning" not in capsys.readouterr().err


@pytest.mark.parametrize("host", ["localhost", "::1"])
def test_other_loopback_names_do_not_warn(run_serve, capsys, host) -> None:
    created = run_serve("--ws-host", host)
    assert created["host"] == host
    assert "warning" not in capsys.readouterr().err


def test_all_interfaces_with_execute_warns_robot_can_be_driven(run_serve, capsys) -> None:
    created = run_serve("--ws-host", "0.0.0.0", "--execute")
    assert created["host"] == "0.0.0.0"
    err = capsys.readouterr().err
    assert "host=0.0.0.0" in err
    assert "warning: --ws-host 0.0.0.0" in err
    assert "no authentication" in err
    assert "port 9876 can send tasks that drive the robot" in err


def test_all_interfaces_plan_only_warns_without_claiming_motion(run_serve, capsys) -> None:
    run_serve("--ws-host", "0.0.0.0")
    err = capsys.readouterr().err
    assert "no authentication" in err
    assert "port 9876 can send tasks." in err
    assert "drive the robot" not in err


def test_help_names_the_flag_and_default(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["apyrobo", "serve", "--help"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "--ws-host HOST" in out
    assert "default: 127.0.0.1" in out
    assert "no authentication" in out


def test_docker_demo_still_listens_inside_its_container() -> None:
    # In a container 127.0.0.1 is the container's own loopback, so the
    # published port only reaches the server if it binds all interfaces.
    compose = (ROOT / "docker" / "docker-compose-demo.yml").read_text()
    serve_line = next(line for line in compose.splitlines() if "apyrobo serve" in line)
    args = shlex.split(serve_line.strip().rstrip('"'))
    assert args[args.index("--ws-host") + 1] == "0.0.0.0"


def test_gazebo_nav_serve_listens_inside_its_container() -> None:
    # The TypeScript x Nav2-in-Gazebo interop job reaches this service through
    # its published port 8765, so it must bind all interfaces too.
    yaml = pytest.importorskip("yaml")
    compose = yaml.safe_load((ROOT / "docker" / "docker-compose.yml").read_text())
    command = compose["services"]["gazebo-nav-serve"]["command"]
    assert command[:2] == ["apyrobo", "serve"]
    assert "websocket" in command
    assert command[command.index("--ws-host") + 1] == "0.0.0.0"
