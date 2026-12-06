"""docs/TURTLEBOT4.md Path B runs without a clone.

Path B (mock adapter, no hardware) is for readers who only have the page in
front of them. It used to say ``pip install -e .  # from the repo root``,
which fails for anyone who never cloned the repository. The script only
needs the published package, so the page installs from PyPI.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "TURTLEBOT4.md"


def _path_b() -> str:
    text = DOC.read_text()
    start = text.index("## Path B")
    end = text.find("\n## ", start + 1)
    return text[start:] if end == -1 else text[start:end]


def _bash_blocks(section: str) -> list[str]:
    return re.findall(r"```bash\n(.*?)```", section, flags=re.S)


def test_path_b_does_not_need_a_clone() -> None:
    for block in _bash_blocks(_path_b()):
        assert "pip install -e" not in block
        assert "repo root" not in block


def test_path_b_installs_the_package_before_running_the_script() -> None:
    blocks = _bash_blocks(_path_b())
    run = [b for b in blocks if "python3 inspect_shelf.py" in b]
    assert run, "Path B should show how to run inspect_shelf.py"
    lines = [line.split("#")[0].strip() for line in run[0].splitlines()]
    assert "pip install apyrobo" in lines
    assert lines.index("pip install apyrobo") < lines.index("python3 inspect_shelf.py")


def test_path_b_names_the_script_file() -> None:
    assert "`inspect_shelf.py`" in _path_b()
