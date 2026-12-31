"""Import one module under stand-in packages without leaking them.

tests/test_ros2_*_mocked.py import an apyrobo ROS 2 module with MagicMock
stand-ins for rclpy and the message packages. Left in ``sys.modules``, those
stand-ins are seen by every test file collected after them: for example
``importlib.util.find_spec("rclpy")`` raises ``ValueError: rclpy.__spec__ is
not set``, and a file that happens to be collected first imports the whole
``apyrobo`` package against the fakes. A test's result then depends on the
order the files run in.

``import_with_fakes`` imports the real ``apyrobo`` package first, imports
the one named module with the stand-ins in place, then puts ``sys.modules``,
the parent package's attribute and the adapter registry back as they were
(the fake import registers a ``ros2`` adapter class built on the stand-ins,
which ``Robot.discover("ros2://...")`` would otherwise hand to later tests). The returned module
keeps its own references to the stand-ins, so tests that use it (and
``patch.object`` on it) behave exactly as before.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Mapping
from types import ModuleType
from typing import Any

_MISSING = object()


def import_with_fakes(name: str, fakes: Mapping[str, Any]) -> ModuleType:
    """Import ``name`` with ``fakes`` in ``sys.modules`` and return it.

    A real package already in ``sys.modules`` (the ROS 2 integration image
    pre-imports them in tests/conftest.py) is kept, as ``setdefault`` did.
    """
    import apyrobo  # noqa: F401  (the real package, imported without fakes)
    from apyrobo.core.adapters import _ADAPTER_REGISTRY

    parent_name, _, child = name.rpartition(".")
    parent = importlib.import_module(parent_name)
    keys = [*fakes, name]
    saved = {key: sys.modules.get(key, _MISSING) for key in keys}
    saved_attr = getattr(parent, child, _MISSING)
    saved_registry = dict(_ADAPTER_REGISTRY)
    try:
        for key, fake in fakes.items():
            sys.modules.setdefault(key, fake)
        sys.modules.pop(name, None)
        return importlib.import_module(name)
    finally:
        for key, value in saved.items():
            if value is _MISSING:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value
        if saved_attr is _MISSING:
            if hasattr(parent, child):
                delattr(parent, child)
        else:
            setattr(parent, child, saved_attr)
        _ADAPTER_REGISTRY.clear()
        _ADAPTER_REGISTRY.update(saved_registry)
