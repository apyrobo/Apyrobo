"""pyproject files use the SPDX licence form setuptools asks for.

setuptools deprecated ``license = { text = ... }`` and ``License ::``
classifiers and says projects must drop them by 2027-02-18, after which a
build from source may fail. These checks keep the old form from coming back.
"""
from __future__ import annotations

from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    tomllib = pytest.importorskip("tomli")

ROOT = Path(__file__).resolve().parent.parent
PYPROJECTS = [ROOT / "pyproject.toml", *sorted((ROOT / "packages").glob("*/pyproject.toml"))]


def _version_floor(requires: list[str]) -> int:
    for req in requires:
        if req.replace(" ", "").startswith("setuptools>="):
            return int(req.split(">=")[1].split(".")[0])
    raise AssertionError(f"no setuptools>= floor in {requires}")


@pytest.mark.parametrize("path", PYPROJECTS, ids=lambda p: str(p.relative_to(ROOT)))
def test_license_is_spdx_string(path: Path) -> None:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    project = data["project"]
    if "license" in project:
        assert isinstance(project["license"], str), "use license = \"Apache-2.0\", not a table"
        assert project["license"] == "Apache-2.0"
    for c in project.get("classifiers", []):
        assert not c.startswith("License ::"), f"drop the {c!r} classifier"
    # The SPDX string needs setuptools 77 or newer to build.
    if "license" in project and "setuptools" in data["build-system"]["build-backend"]:
        assert _version_floor(data["build-system"]["requires"]) >= 77


def test_root_ships_its_licence_file() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    files = data["project"].get("license-files", [])
    assert files == ["LICENSE"]
    assert (ROOT / "LICENSE").is_file()


def test_skill_packaging_template_uses_spdx_string() -> None:
    text = (ROOT / "docs" / "skill_packaging.md").read_text(encoding="utf-8")
    assert 'license = { text' not in text
    assert 'license = "Apache-2.0"' in text
    assert '"setuptools>=77"' in text
