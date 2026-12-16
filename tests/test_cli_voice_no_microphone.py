"""`apyrobo listen` and `apyrobo voice --listen` with no way to record.

The sounddevice package needs the system PortAudio library, which pip does not
install on Linux, and then a microphone. Without either one the commands ended
in a traceback. They now print one error that says what is missing and exit 1.
"""

from __future__ import annotations

import sys
import types

import pytest

from apyrobo import cli

LISTEN_COMMANDS = [
    ("listen",),
    ("listen", "--adapter", "openai"),
    ("voice", "--listen", "--adapter", "whisper", "--max-turns", "1"),
    ("voice", "--listen", "--adapter", "openai", "--max-turns", "1"),
]


class _NoPortAudio:
    """Fails `import sounddevice` the way the package does without PortAudio."""

    def find_spec(self, name, path=None, target=None):
        if name == "sounddevice":
            raise OSError("PortAudio library not found")
        return None


class _PortAudioError(Exception):
    pass


def _fake_sounddevice(error: Exception) -> types.ModuleType:
    def rec(*args, **kwargs):
        raise error

    module = types.ModuleType("sounddevice")
    module.PortAudioError = _PortAudioError
    module.rec = rec
    return module


@pytest.fixture(autouse=True)
def numpy_importable(monkeypatch):
    # numpy is imported first and is not a test dependency.
    monkeypatch.setitem(sys.modules, "numpy", types.ModuleType("numpy"))


def _run(monkeypatch, capsys, argv) -> tuple[int, str]:
    monkeypatch.setattr(sys, "argv", ["apyrobo", *argv])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    return exc.value.code, capsys.readouterr().err


def _mock_hint(argv) -> str:
    command = "voice --listen" if argv[0] == "voice" else "listen"
    return f"apyrobo {command} --adapter mock"


@pytest.mark.parametrize("argv", LISTEN_COMMANDS, ids=" ".join)
def test_missing_portaudio_names_the_system_package(monkeypatch, capsys, argv):
    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    monkeypatch.setattr(sys, "meta_path", [_NoPortAudio(), *sys.meta_path])
    code, err = _run(monkeypatch, capsys, argv)
    assert code == 1
    assert "sudo apt install libportaudio2" in err
    assert _mock_hint(argv) in err


@pytest.mark.parametrize("argv", LISTEN_COMMANDS, ids=" ".join)
def test_no_microphone_says_so(monkeypatch, capsys, argv):
    error = _PortAudioError("Error querying device -1")
    monkeypatch.setitem(sys.modules, "sounddevice", _fake_sounddevice(error))
    code, err = _run(monkeypatch, capsys, argv)
    assert code == 1
    assert "could not record from a microphone (Error querying device -1)" in err
    assert _mock_hint(argv) in err


@pytest.mark.parametrize("argv", LISTEN_COMMANDS, ids=" ".join)
@pytest.mark.parametrize("error", [OSError("disk full"), RuntimeError("a bug")], ids=repr)
def test_other_errors_are_not_hidden(monkeypatch, argv, error):
    monkeypatch.setitem(sys.modules, "sounddevice", _fake_sounddevice(error))
    monkeypatch.setattr(sys, "argv", ["apyrobo", *argv])
    with pytest.raises(type(error), match=str(error)):
        cli.main()
