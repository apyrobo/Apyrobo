"""OpenAI voice names gpt-transcribe as whisper-1's replacement.

OpenAI shuts down whisper-1 on 26 February 2027 and names gpt-transcribe as
its replacement on the same transcriptions endpoint, with the same request.
OpenAI names no model for its speech endpoint after 6 January 2027, so the
speaking error no longer suggests setting one that the endpoint still takes.
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import pytest

from apyrobo import cli
from apyrobo.voice import (
    OPENAI_STT_MODEL_ENV,
    OPENAI_TTS_MODEL_ENV,
    OpenAIVoiceAdapter,
    OpenAIVoiceError,
)


@pytest.fixture(autouse=True)
def fake_openai(monkeypatch):
    monkeypatch.delenv(OPENAI_TTS_MODEL_ENV, raising=False)
    monkeypatch.delenv(OPENAI_STT_MODEL_ENV, raising=False)
    client = MagicMock()
    client.audio.speech.create.side_effect = RuntimeError("model_not_found")
    client.audio.transcriptions.create.side_effect = RuntimeError("model_not_found")
    module = types.ModuleType("openai")
    module.OpenAI = MagicMock(return_value=client)
    monkeypatch.setitem(sys.modules, "openai", module)
    return client


def _help(monkeypatch, capsys, command: str) -> str:
    monkeypatch.setattr(sys, "argv", ["apyrobo", command, "--help"])
    with pytest.raises(SystemExit):
        cli.main()
    return " ".join(capsys.readouterr().out.split())


def test_transcription_error_names_gpt_transcribe(tmp_path):
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")
    with pytest.raises(OpenAIVoiceError) as exc:
        OpenAIVoiceAdapter().listen_from_file(str(audio))
    assert f"{OPENAI_STT_MODEL_ENV}=gpt-transcribe" in str(exc.value)


def test_speech_error_offers_no_model_after_the_shutdown():
    with pytest.raises(OpenAIVoiceError) as exc:
        OpenAIVoiceAdapter().speak("hello")
    message = str(exc.value)
    assert "still accepts" not in message
    assert "names no model" in message
    assert "piper" in message


@pytest.mark.parametrize("command", ["listen", "voice"])
def test_help_names_gpt_transcribe(monkeypatch, capsys, command):
    out = _help(monkeypatch, capsys, command)
    assert f"{OPENAI_STT_MODEL_ENV}=gpt-transcribe" in out


def test_transcription_sends_the_set_model(monkeypatch, fake_openai, tmp_path):
    monkeypatch.setenv(OPENAI_STT_MODEL_ENV, "gpt-transcribe")
    fake_openai.audio.transcriptions.create.side_effect = None
    fake_openai.audio.transcriptions.create.return_value = MagicMock(text="go to the dock")
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")
    OpenAIVoiceAdapter().listen_from_file(str(audio))
    kwargs = fake_openai.audio.transcriptions.create.call_args.kwargs
    assert kwargs["model"] == "gpt-transcribe"
    assert set(kwargs) == {"model", "file"}
