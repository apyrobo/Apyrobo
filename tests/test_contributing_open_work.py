"""CONTRIBUTING.md offers only open work, and says the repo is public.

It used to open with "We're currently building privately ... once the
repository goes public", and its Good First Issues and Help Wanted tables
offered work the repo already ships (the MuJoCo adapter, the Kubernetes
template, the Piper voice adapter, the MoveIt adapter, the migration guide).
It also said ROADMAP.md items carry a good-first-issue label, which none do.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTRIBUTING = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
ROADMAP = (ROOT / "ROADMAP.md").read_text(encoding="utf-8")

# Work the old tables offered as open, and the file that shows it is done.
SHIPPED = {
    "MuJoCo": "apyrobo/sim/mujoco.py",
    "Kubernetes": "k8s/kustomization.yaml",
    "Piper": "apyrobo/voice.py",
    "MoveIt": "apyrobo/moveit.py",
    "migration guide": "MIGRATION.md",
}


def _slug(heading: str) -> str:
    slug = re.sub(r"[^\w\s-]", "", heading.strip().lower())
    return re.sub(r"\s+", "-", slug)


def test_does_not_say_the_repo_is_private() -> None:
    lowered = CONTRIBUTING.lower()
    assert "building privately" not in lowered
    assert "goes public" not in lowered


def test_does_not_offer_shipped_work_as_open() -> None:
    for name, path in SHIPPED.items():
        assert (ROOT / path).exists(), path
        assert name.lower() not in CONTRIBUTING.lower(), (
            f"CONTRIBUTING.md offers {name!r} work, but {path} already ships it"
        )


def test_every_badge_it_names_is_used_in_the_roadmap() -> None:
    badges = set(re.findall(r"img\.shields\.io/badge/-([^-)]+)-", CONTRIBUTING))
    assert badges, "expected the help-wanted badge in CONTRIBUTING.md"
    for badge in badges:
        assert badge in ROADMAP, f"ROADMAP.md has no item labeled {badge!r}"


def test_roadmap_anchors_resolve() -> None:
    anchors = re.findall(r"\(ROADMAP\.md#([^)]+)\)", CONTRIBUTING)
    assert anchors, "expected a link into ROADMAP.md"
    slugs = {_slug(h) for h in re.findall(r"^#+ (.+)$", ROADMAP, re.M)}
    for anchor in anchors:
        assert anchor in slugs, f"ROADMAP.md has no heading for #{anchor}"


def test_local_links_exist() -> None:
    for target in re.findall(r"\]\(([^)#:]+)(?:#[^)]*)?\)", CONTRIBUTING):
        assert (ROOT / target).exists(), target
