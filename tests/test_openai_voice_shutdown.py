"""OpenAI voice when OpenAI's speech models go away.

OpenAI shuts down every model its speech endpoint takes (tts-1 included) on
6 January 2027 and whisper-1 on 26 February 2027. A failed call used to end in
a traceback (OpenAIVoiceAdapter) or in empty audio with a bare warning
(SpeechAdapter). It now says what failed, the shutdown date and the offline
adapters, and both model names can be set without code.
"""

from __future__ import annotations

import logging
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
    SpeechAdapter,
    VoiceConfig,
)


class _ModelGoneError(Exception):
    pass


def _fake_openai(monkeypatch, error: Exception | None = None) -> MagicMock:
    client = MagicMock()
    if error is not None:
        client.audio.speech.create.side_effect = error
        client.audio.transcriptions.create.side_effect = error
    module = types.ModuleType("openai")
    module.OpenAI = MagicMock(return_value=client)
    monkeypatch.setitem(sys.modules, "openai", module)
    return client


@pytest.fixture(autouse=True)
def no_model_env(monkeypatch):
    monkeypatch.delenv(OPENAI_TTS_MODEL_ENV, raising=False)
    monkeypatch.delenv(OPENAI_STT_MODEL_ENV, raising=False)


def test_speak_failure_names_shutdown_and_offline_adapter(monkeypatch):
    _fake_openai(monkeypatch, _ModelGoneError("model_not_found: tts-1"))
    with pytest.raises(OpenAIVoiceError) as exc:
        OpenAIVoiceAdapter().speak("hello")
    message = str(exc.value)
    assert "model_not_found: tts-1" in message
    assert "'tts-1'" in message
    assert "6 January 2027" in message
    assert "piper" in message
    assert OPENAI_TTS_MODEL_ENV in message


def test_transcription_failure_names_shutdown_and_offline_adapter(monkeypatch, tmp_path):
    _fake_openai(monkeypatch, _ModelGoneError("model_not_found: whisper-1"))
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")
    with pytest.raises(OpenAIVoiceError) as exc:
        OpenAIVoiceAdapter().listen_from_file(str(audio))
    message = str(exc.value)
    assert "26 February 2027" in message
    assert "whisper adapter" in message
    assert OPENAI_STT_MODEL_ENV in message


def test_models_can_be_set_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv(OPENAI_TTS_MODEL_ENV, "my-tts")
    monkeypatch.setenv(OPENAI_STT_MODEL_ENV, "my-stt")
    client = _fake_openai(monkeypatch)
    client.audio.transcriptions.create.return_value = MagicMock(text=" hi ")
    adapter = OpenAIVoiceAdapter()
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")
    assert adapter.listen_from_file(str(audio)) == "hi"
    assert client.audio.transcriptions.create.call_args.kwargs["model"] == "my-stt"
    assert adapter._tts_model == "my-tts"


def test_defaults_are_unchanged_without_env():
    adapter = OpenAIVoiceAdapter()
    assert adapter._model == "whisper-1"
    assert adapter._tts_model == "tts-1"


def test_explicit_model_beats_environment(monkeypatch):
    monkeypatch.setenv(OPENAI_TTS_MODEL_ENV, "env-tts")
    assert OpenAIVoiceAdapter(tts_model="arg-tts")._tts_model == "arg-tts"


def test_speech_adapter_uses_configured_models(monkeypatch):
    client = _fake_openai(monkeypatch)
    client.audio.speech.create.return_value = MagicMock(content=b"mp3")
    client.audio.transcriptions.create.return_value = MagicMock(text="ok")
    config = VoiceConfig(
        stt_backend="openai", tts_backend="openai", openai_api_key="k",
        openai_stt_model="stt-x", openai_tts_model="tts-x",
    )
    adapter = SpeechAdapter(config)
    assert adapter.synthesize("hi").audio_bytes == b"mp3"
    assert client.audio.speech.create.call_args.kwargs["model"] == "tts-x"
    assert adapter.transcribe(b"RIFF").text == "ok"
    assert client.audio.transcriptions.create.call_args.kwargs["model"] == "stt-x"


def test_speech_adapter_failure_carries_the_reason(monkeypatch, caplog):
    _fake_openai(monkeypatch, _ModelGoneError("model_not_found"))
    adapter = SpeechAdapter(VoiceConfig(
        stt_backend="openai", tts_backend="openai", openai_api_key="k",
    ))
    with caplog.at_level(logging.WARNING, logger="apyrobo.voice"):
        synth = adapter.synthesize("hi")
        heard = adapter.transcribe(b"RIFF")
    assert synth.audio_bytes == b""
    assert "6 January 2027" in synth.error
    assert heard.text == ""
    assert "26 February 2027" in heard.error
    assert "6 January 2027" in caplog.text


def test_speech_adapter_success_has_no_error(monkeypatch):
    client = _fake_openai(monkeypatch)
    client.audio.speech.create.return_value = MagicMock(content=b"mp3")
    adapter = SpeechAdapter(VoiceConfig(tts_backend="openai", openai_api_key="k"))
    assert adapter.synthesize("hi").error == ""


def test_cli_prints_one_error_not_a_traceback(monkeypatch, capsys):
    exc = OpenAIVoiceError("OpenAI text-to-speech failed ... 6 January 2027 ...")
    with pytest.raises(SystemExit) as code:
        cli._voice_listen_failed(exc, "openai", "voice --listen")
    assert code.value.code == 1
    err = capsys.readouterr().err
    assert err.startswith("Error: OpenAI text-to-speech failed")
    assert "apyrobo voice --listen --adapter mock" in err
    assert "Traceback" not in err


def test_cli_help_names_the_dates(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["apyrobo", "voice", "--help"])
    with pytest.raises(SystemExit):
        cli.main()
    out = " ".join(capsys.readouterr().out.split())
    assert "6 January 2027" in out
    assert OPENAI_TTS_MODEL_ENV in out
