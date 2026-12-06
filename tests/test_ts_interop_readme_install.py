"""demos/ts_interop/README.md 'Run it' works for a reader who only has the page.

The demo spawns ``apyrobo serve --execute``, and execute mode is newer than
apyrobo 4.0.0 on PyPI, which rejects it ("unrecognized arguments: --execute").
The steps also build the TypeScript client from ``packages/`` and run a script
from ``demos/``, so the reader needs the repository. The page clones it and
installs APYROBO from the clone before the first ``cd``.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "demos" / "ts_interop" / "README.md"


def _run_it() -> str:
    text = DOC.read_text()
    start = text.index("## Run it (mock robot")
    end = text.find("\n## ", start + 1)
    return text[start:] if end == -1 else text[start:end]


def _commands() -> list[str]:
    blocks = re.findall(r"```bash\n(.*?)```", _run_it(), flags=re.S)
    assert blocks, "'Run it' should show its commands in a bash block"
    commands: list[str] = []
    for line in blocks[0].splitlines():
        for part in line.split("#")[0].split("&&"):
            if part.strip():
                commands.append(" ".join(part.split()))
    return commands


def test_run_it_does_not_install_the_pypi_release() -> None:
    assert "pip install apyrobo" not in _commands()


def test_run_it_clones_then_installs_from_the_clone_before_building() -> None:
    commands = _commands()
    clone = commands.index("git clone https://github.com/apyrobo/Apyrobo")
    enter = commands.index("cd Apyrobo")
    install = commands.index("pip install .")
    build = next(i for i, c in enumerate(commands) if c.startswith("cd packages/apyrobo-client-ts"))
    demo = commands.index("node demos/ts_interop/demo.mjs")
    assert clone < enter < install < build < demo


def test_run_it_says_why_it_installs_from_the_clone() -> None:
    section = _run_it()
    assert "--execute" in section.split("```bash")[0]
    assert "4.0.0" in section
