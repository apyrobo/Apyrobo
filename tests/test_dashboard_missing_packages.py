"""What a user sees when uvicorn is installed but fastapi is not.

That is the state once the MCP SDK is installed next to apyrobo: it depends on
uvicorn, not on fastapi. apyrobo dashboard then connected to the robot and ended in a
traceback, and apyrobo doctor said that apyrobo registry start would work.
"""

from __future__ import annotations

import importlib.util
import sys
from unittest.mock import MagicMock

import pytest

from apyrobo import cli


def installed(monkeypatch, *names: str) -> None:
    """Make uvicorn and fastapi importable only if they are in names."""
    for name in ("uvicorn", "fastapi"):
        # None makes `import name` raise ImportError, installed or not.
        monkeypatch.setitem(sys.modules, name, MagicMock() if name in names else None)


@pytest.mark.parametrize(
    ("have", "missing"), [(("uvicorn",), "fastapi"), (("fastapi",), "uvicorn"), ((), "uvicorn")]
)
def test_dashboard_names_the_missing_package_before_connecting(
    monkeypatch, capsys, have, missing
) -> None:
    installed(monkeypatch, *have)
    discover = MagicMock()
    monkeypatch.setattr(cli.Robot, "discover", discover)
    monkeypatch.setattr(sys, "argv", ["apyrobo", "dashboard"])

    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert exit_info.value.code == 1
    captured = capsys.readouterr()
    assert captured.err.splitlines() == [
        f"Error: {missing} is required for the dashboard.",
        "Install with: pip install 'apyrobo[dashboard]'",
    ]
    assert captured.out == ""
    discover.assert_not_called()


@pytest.mark.parametrize(
    ("have", "ready"),
    [(("uvicorn", "fastapi"), True), (("uvicorn",), False), (("fastapi",), False), ((), False)],
)
def test_doctor_offers_registry_start_only_with_both_packages(monkeypatch, have, ready) -> None:
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, package=None: object() if name in have else None
    )
    assert cli._registry_server_installed() is ready
