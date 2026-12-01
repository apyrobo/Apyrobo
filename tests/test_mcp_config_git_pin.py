"""``apyrobo mcp config`` pins the commit a git install came from.

Until ``apyrobo mcp`` is on PyPI, the printed config installs from GitHub.
Without a ref that follows ``main``, so a client restarted later can run a
different build than the one the user just tried with
``uvx --from git+https://github.com/apyrobo/Apyrobo@<sha>``. When the running
install records that commit (PEP 610 ``direct_url.json``), the config pins it.
"""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pytest

from apyrobo import mcp_clients
from apyrobo.mcp_clients import GIT_SOURCE

SHA = "3c9b886d0e1f2a3b4c5d6e7f8091a2b3c4d5e6f7"


class _Dist:
    def __init__(self, text):
        self._text = text

    def read_text(self, name):
        assert name == "direct_url.json"
        return self._text


def _fake_install(monkeypatch, payload):
    text = payload if payload is None or isinstance(payload, str) else json.dumps(payload)
    monkeypatch.setattr("importlib.metadata.distribution", lambda name: _Dist(text))


def _git(url="https://github.com/apyrobo/Apyrobo", commit=SHA, vcs="git"):
    return {"url": url, "vcs_info": {"vcs": vcs, "commit_id": commit}}


@pytest.mark.parametrize("url", [
    "https://github.com/apyrobo/Apyrobo",
    "https://github.com/apyrobo/apyrobo.git",
    "git+https://github.com/apyrobo/Apyrobo",
])
def test_git_install_of_this_repo_reports_its_commit(monkeypatch, url):
    _fake_install(monkeypatch, _git(url=url))
    assert mcp_clients.installed_git_commit() == SHA


@pytest.mark.parametrize("payload", [
    None,                                                     # PyPI wheel: no direct_url.json
    {"url": "file:///home/me/apyrobo", "dir_info": {"editable": True}},  # pip install -e .
    _git(url="https://github.com/someone/fork"),              # another repository
    _git(vcs="hg"),
    _git(commit="main"),
    _git(commit=None),
    "not json",
    ["a", "list"],
])
def test_anything_else_reports_no_commit(monkeypatch, payload):
    _fake_install(monkeypatch, payload)
    assert mcp_clients.installed_git_commit() is None


def test_missing_distribution_reports_no_commit(monkeypatch):
    import importlib.metadata

    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "distribution", missing)
    assert mcp_clients.installed_git_commit() is None


def test_unreleased_version_pins_the_installed_commit(monkeypatch):
    _fake_install(monkeypatch, _git())
    assert mcp_clients._uvx_source("4.1.0") == ["--from", f"{GIT_SOURCE}@{SHA}"]


def test_llm_extra_keeps_the_pin(monkeypatch):
    _fake_install(monkeypatch, _git())
    assert mcp_clients._uvx_source("4.1.0", flags=["--provider", "llm"]) == [
        "--from", f"apyrobo[llm] @ {GIT_SOURCE}@{SHA}"]


def test_without_a_git_install_the_source_is_unchanged(monkeypatch):
    _fake_install(monkeypatch, None)
    assert mcp_clients._uvx_source("4.1.0") == ["--from", GIT_SOURCE]


def test_a_pypi_version_never_pins(monkeypatch):
    _fake_install(monkeypatch, _git())
    assert mcp_clients._uvx_source("4.2.0") == []
    assert mcp_clients._uvx_source("4.2.0", flags=["--provider", "llm"]) == [
        "--from", "apyrobo[llm]"]


def test_printed_config_carries_the_pin(monkeypatch, tmp_path):
    _fake_install(monkeypatch, _git())
    monkeypatch.setattr(mcp_clients, "__version__", "4.1.0")
    uvx = tmp_path / "uvx"
    uvx.write_text("")
    args = SimpleNamespace(client="claude-desktop", launcher="auto", name="apyrobo",
                           cfg_robot=None, cfg_policy=None, cfg_policy_file=None,
                           cfg_max_speed=0.5, cfg_no_go=["2,2,4,4"])
    out, err = io.StringIO(), io.StringIO()
    code = mcp_clients.main(args, stdout=out, stderr=err,
                            which=lambda name: str(uvx) if name == "uvx" else None)
    assert code == 0
    server = json.loads(out.getvalue())["mcpServers"]["apyrobo"]
    assert server["args"] == ["--from", f"{GIT_SOURCE}@{SHA}", "apyrobo", "mcp",
                              "--max-speed", "0.5", "--no-go", "2,2,4,4"]
