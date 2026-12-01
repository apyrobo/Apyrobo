"""unitree:// refuses a move or turn sent before connect().

With the SDK installed, Robot.discover() builds a UnitreeAdapter but does not
connect it. A move or rotate sent then reached no SportClient, yet still moved
the reported position and returned normally, so the caller saw success while
the robot stood still. Both now raise ConnectionError and leave the state alone.
"""

from __future__ import annotations

import re

import pytest

from apyrobo.core import unitree_adapter
from apyrobo.core.unitree_adapter import UnitreeAdapter


class FakeSportClient:
    def __init__(self) -> None:
        self.moves: list[tuple[float, float, float]] = []

    def Move(self, vx: float, vy: float, vyaw: float) -> None:  # noqa: N802 - SDK name
        self.moves.append((vx, vy, vyaw))


@pytest.fixture
def sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(unitree_adapter, "_UNITREE_SDK_AVAILABLE", True)


def test_move_before_connect_is_refused_and_position_unchanged(sdk):
    adapter = UnitreeAdapter("go2@192.168.1.10")
    before = adapter.get_position()
    with pytest.raises(ConnectionError, match=r"not connected.*did not move.*connect\(\)"):
        adapter.move(2.0, 1.0)
    assert adapter.get_position() == before


def test_rotate_before_connect_is_refused_and_heading_unchanged(sdk):
    adapter = UnitreeAdapter("go2@192.168.1.10")
    before = adapter.get_orientation()
    with pytest.raises(ConnectionError, match=r"not connected.*did not move"):
        adapter.rotate(1.57)
    assert adapter.get_orientation() == before


def test_connected_move_and_rotate_still_reach_the_sport_client(sdk):
    adapter = UnitreeAdapter("go2@192.168.1.10")
    client = FakeSportClient()
    adapter._sport_client = client  # what a successful connect() leaves behind
    adapter.move(1.0, 0.0)
    adapter.rotate(0.5)
    assert len(client.moves) == 2


def test_without_the_sdk_the_install_hint_still_comes_first(monkeypatch):
    monkeypatch.setattr(unitree_adapter, "_UNITREE_SDK_AVAILABLE", False)
    adapter = UnitreeAdapter("go2")
    with pytest.raises(ImportError, match="pip install"):
        adapter.move(1.0, 0.0)


def test_usage_docstring_is_synchronous_and_connects_first():
    doc = UnitreeAdapter.__doc__ or ""
    usage = doc.split("Usage::", 1)[1]
    assert "await" not in usage  # Robot.discover and Robot.move are synchronous
    assert re.search(r"robot\.connect\(\)[^\n]*\n\s*robot\.move\(", usage)
