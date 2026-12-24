"""``--policy`` given a file path points at ``--policy-file``.

``--policy`` only takes ``default`` or ``strict``; a policy file goes to
``--policy-file``. ``apyrobo mcp --policy my_policy.yaml`` used to fail with
"invalid choice: 'my_policy.yaml' (choose from 'default', 'strict')" and
nothing about the flag the user meant.
"""

from __future__ import annotations

import sys

import pytest

from apyrobo import cli


def _run(monkeypatch, capsys, argv: list[str]) -> tuple[int, str]:
    monkeypatch.setattr(sys, "argv", ["apyrobo", *argv])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    return exc.value.code, capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["mcp", "--policy", "my_policy.yaml"],
        ["mcp", "--policy=my_policy.yaml"],
        ["mcp", "selftest", "--policy", "my_policy.yaml"],
        ["mcp", "config", "claude-code", "--policy", "my_policy.yaml"],
    ],
)
def test_policy_path_names_policy_file(monkeypatch, capsys, argv):
    code, err = _run(monkeypatch, capsys, argv)
    assert code == 2
    assert "invalid choice: 'my_policy.yaml'" in err
    assert "to load a policy file, use --policy-file my_policy.yaml" in err


def test_policy_hint_names_the_value_given(monkeypatch, capsys):
    code, err = _run(monkeypatch, capsys, ["mcp", "--policy", "/etc/robot/p.json"])
    assert code == 2
    assert "use --policy-file /etc/robot/p.json" in err


def test_other_invalid_choices_get_no_policy_hint(monkeypatch, capsys):
    code, err = _run(monkeypatch, capsys, ["mcp", "config", "nosuch"])
    assert code == 2
    assert "invalid choice: 'nosuch'" in err
    assert "--policy-file" not in err.splitlines()[-1]


@pytest.mark.parametrize("value", ["default", "strict"])
def test_valid_policy_values_still_run(monkeypatch, capsys, value):
    monkeypatch.setattr(sys, "argv", ["apyrobo", "mcp", "--policy", value, "selftest"])
    try:
        cli.main()
        code = 0
    except SystemExit as exc:
        code = exc.code or 0
    captured = capsys.readouterr()
    assert code == 0
    assert "checks passed" in captured.out
    assert "--policy-file" not in captured.err
