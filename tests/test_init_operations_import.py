"""apyrobo/__init__.py imports each operations name once and re-exports it."""

from pathlib import Path

import apyrobo
import apyrobo.operations as operations

NAMES = ["BatteryMonitor", "MapManager", "TeleoperationBridge", "WebhookEmitter"]


def test_operations_names_are_the_operations_objects():
    for name in NAMES:
        assert getattr(apyrobo, name) is getattr(operations, name)


def test_operations_imported_from_one_statement():
    source = Path(apyrobo.__file__).read_text(encoding="utf-8")
    assert source.count("from apyrobo.operations import") == 1
