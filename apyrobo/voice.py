"""
Voice/Speech adapter — STT input and TTS output for robot interaction.

VC-01: Provides VoiceAdapter ABC with concrete implementations:
    - WhisperAdapter: local STT via openai-whisper + piper TTS
    - PiperAdapter: lightweight local TTS via piper-tts
    - OpenAIVoiceAdapter: cloud STT/TTS via OpenAI Whisper + TTS APIs
    - MockVoiceAdapter: deterministic adapter for testing

Also provides voice_loop() helper for interactive listen-plan-execute-speak cycles.
"""

from __future__ import annotations

import abc
import io
import logging
import os
import tempfile
import wave
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# OpenAI speech models and their announced shutdown dates
# ---------------------------------------------------------------------------

# OpenAI shuts down every model its speech endpoint (/v1/audio/speech) takes,
# tts-1 included, on 6 January 2027, and whisper-1 on its transcriptions
# endpoint on 26 February 2027. Both defaults can be changed without code:
# set these environment variables, or pass tts_model / model to
# OpenAIVoiceAdapter, or openai_tts_model / openai_stt_model to VoiceConfig.
OPENAI_TTS_MODEL_ENV = "APYROBO_OPENAI_TTS_MODEL"
OPENAI_STT_MODEL_ENV = "APYROBO_OPENAI_STT_MODEL"
OPENAI_TTS_SHUTDOWN = "6 January 2027"
OPENAI_STT_SHUTDOWN = "26 February 2027"


def _default_openai_tts_model() -> str:
    return os.environ.get(OPENAI_TTS_MODEL_ENV) or "tts-1"


def _default_openai_stt_model() -> str:
    return os.environ.get(OPENAI_STT_MODEL_ENV) or "whisper-1"


class OpenAIVoiceError(RuntimeError):
    """An OpenAI speech or transcription call failed.

    The message names the error, the model, OpenAI's shutdown date for that
    endpoint and the offline adapters that keep working.
    """


def _openai_speech_failed(exc: Exception, model: str) -> str:
    return (
        f"OpenAI text-to-speech failed with model {model!r} ({exc}). "
        f"OpenAI shuts down every model its speech endpoint takes, tts-1 "
        f"included, on {OPENAI_TTS_SHUTDOWN}; after that this adapter cannot "
        f"speak, because OpenAI names no model for that endpoint after it. Use "
        f"the offline piper adapter instead (or mock to try without audio). "
        f"Before then, {OPENAI_TTS_MODEL_ENV} sets the model."
    )


def _openai_transcription_failed(exc: Exception, model: str) -> str:
    return (
        f"OpenAI transcription failed with model {model!r} ({exc}). "
        f"OpenAI shuts down whisper-1 on {OPENAI_STT_SHUTDOWN}. Use the offline "
        f"whisper adapter instead (or mock to try without a microphone), or set "
        f"{OPENAI_STT_MODEL_ENV}=gpt-transcribe, which OpenAI names as the "
        f"replacement on the same transcriptions endpoint."
    )


def _through_enforcer(robot: Any, safety_policy: Any = None) -> Any:
    """Return *robot* wrapped in a SafetyEnforcer, unless it already is one.

    Voice commands run through the enforcer like every other command, so a
    heard "at speed 5" is clamped to the policy's max speed and no-go zones
    are checked. *safety_policy* is a SafetyPolicy or a registered name;
    None means "default".
    """
    from apyrobo.safety.enforcer import SafetyEnforcer

    if isinstance(robot, SafetyEnforcer):
        return robot
    policy = safety_policy if safety_policy is not None else "default"
    return SafetyEnforcer(robot, policy=policy)


# The MCP wording names MCP tools and the server; a voice user has neither.
_MCP_ONLY_HINT = "use move_to and rotate directly, or start the server with --provider llm"


def _run_task(agent: Any, robot: Any, text: str, robot_uri: str | None = None) -> Any:
    """Run a heard task, held to the checks ``apyrobo mcp`` makes.

    The rule planner drives to one place per step and falls back to a status
    report on a task it does not recognise, so "go to (3, 3) then go to
    (-2, 1)" would drive only to (-2, 1), and "go 2 meters forward" would end
    in "completed" with nothing done. With the rule planner, such a task is not
    run: the result is "failed" with the reason ``apyrobo mcp`` gives. Other
    tasks run with their coordinates spelled the way the planner reads them.
    """
    from apyrobo.skills.agent import RuleBasedProvider

    if not isinstance(getattr(agent, "provider", None), RuleBasedProvider):
        return agent.execute(task=text, robot=robot)

    from apyrobo.core.schemas import TaskResult, TaskStatus
    from apyrobo.mcp_server import RobotToolbox

    uri = robot_uri or str(getattr(robot, "robot_id", "this robot"))
    toolbox = RobotToolbox(robot, robot, agent, uri)
    _, plan = toolbox._plan(text)
    reason = plan.get("reason")
    if reason is not None:
        reason = reason.replace(_MCP_ONLY_HINT, "use an LLM provider (--provider llm)")
        return TaskResult(task_name=text, status=TaskStatus.FAILED, error=reason)
    return agent.execute(task=toolbox._rule_planner_text(text), robot=robot)


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class VoiceAdapter(abc.ABC):
    """
    Abstract voice adapter for speech-to-text and text-to-speech.

    Subclass this to add new STT/TTS backends.
    """

    @abc.abstractmethod
    def listen(self, timeout_s: float = 5.0) -> str:
        """Record audio and return transcribed text."""
        ...

    @abc.abstractmethod
    def speak(self, text: str) -> None:
        """Convert text to speech and play it."""
        ...

    def is_available(self) -> bool:
        """Check if the adapter's dependencies are installed."""
        return True


# ---------------------------------------------------------------------------
# WhisperAdapter — local STT via openai-whisper
# ---------------------------------------------------------------------------

class WhisperAdapter(VoiceAdapter):
    """
    STT using OpenAI's open-source Whisper model (local inference).

    Requires: pip install openai-whisper sounddevice numpy

    For TTS, delegates to piper if available, otherwise uses a simple
    subprocess call.
    """

    def __init__(self, model_size: str = "base", device: str | None = None) -> None:
        self._model_size = model_size
        self._device = device
        self._model: Any = None

    def _load_model(self) -> Any:
        if self._model is None:
            import whisper
            self._model = whisper.load_model(self._model_size, device=self._device)
        return self._model

    def listen(self, timeout_s: float = 5.0) -> str:
        """Record from microphone and transcribe with Whisper."""
        import numpy as np
        import sounddevice as sd

        sample_rate = 16000
        audio = sd.rec(
            int(timeout_s * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
        )
        sd.wait()

        audio_np = audio.flatten()
        model = self._load_model()
        result = model.transcribe(audio_np, fp16=False)
        text = result.get("text", "").strip()
        logger.info("WhisperAdapter.listen: %r", text)
        return text

    def listen_from_file(self, audio_path: str) -> str:
        """Transcribe from an audio file (for testing)."""
        model = self._load_model()
        result = model.transcribe(audio_path, fp16=False)
        text = result.get("text", "").strip()
        logger.info("WhisperAdapter.listen_from_file: %r", text)
        return text

    def transcribe(self, audio: bytes | str) -> str:
        """
        Transcribe audio from a file path (str) or raw audio bytes.

        This is the preferred API for offline, no-API-key transcription.
        Bytes are written to a temporary WAV file before transcription.
        """
        import os

        if isinstance(audio, str):
            return self.listen_from_file(audio)

        # Write bytes to a temp file so whisper can read them
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(audio)
            tmp_path = f.name
        try:
            return self.listen_from_file(tmp_path)
        finally:
            os.unlink(tmp_path)

    def speak(self, text: str) -> None:
        """Speak using piper TTS via subprocess."""
        import subprocess

        try:
            proc = subprocess.run(
                ["piper", "--output_raw"],
                input=text.encode(),
                capture_output=True,
                timeout=30,
            )
            if proc.returncode == 0 and proc.stdout:
                subprocess.run(
                    ["aplay", "-r", "22050", "-f", "S16_LE", "-c", "1"],
                    input=proc.stdout,
                    timeout=30,
                )
            else:
                logger.warning("piper TTS returned non-zero: %d", proc.returncode)
        except FileNotFoundError:
            logger.error("piper or aplay not found — install piper-tts")
            raise

    def is_available(self) -> bool:
        try:
            import whisper  # noqa: F401
            return True
        except ImportError:
            return False


# ---------------------------------------------------------------------------
# PiperAdapter — lightweight local TTS (offline-capable)
# ---------------------------------------------------------------------------

class PiperAdapter(VoiceAdapter):
    """
    TTS-only adapter using piper-tts for fast, offline speech synthesis.

    STT is not supported — listen() raises NotImplementedError.

    Requires: pip install piper-tts (or piper binary on PATH)
    """

    def __init__(self, voice: str | None = None) -> None:
        self._voice = voice

    def listen(self, timeout_s: float = 5.0) -> str:
        raise NotImplementedError("PiperAdapter is TTS-only; use WhisperAdapter for STT")

    def speak(self, text: str) -> None:
        """Synthesize and play speech using piper."""
        import subprocess

        cmd = ["piper", "--output_raw"]
        if self._voice:
            cmd.extend(["--model", self._voice])

        proc = subprocess.run(
            cmd,
            input=text.encode(),
            capture_output=True,
            timeout=30,
        )
        if proc.returncode == 0 and proc.stdout:
            subprocess.run(
                ["aplay", "-r", "22050", "-f", "S16_LE", "-c", "1"],
                input=proc.stdout,
                timeout=30,
            )
        else:
            logger.warning("piper TTS failed: %d", proc.returncode)

    def is_available(self) -> bool:
        import shutil
        return shutil.which("piper") is not None


# ---------------------------------------------------------------------------
# OpenAIVoiceAdapter — cloud STT/TTS via OpenAI APIs
# ---------------------------------------------------------------------------

class OpenAIVoiceAdapter(VoiceAdapter):
    """
    Cloud-based STT (Whisper API) and TTS (OpenAI TTS API).

    Requires: pip install openai sounddevice numpy
    Set OPENAI_API_KEY environment variable.

    OpenAI shuts down tts-1 (and every other speech-endpoint model) on
    6 January 2027 and whisper-1 on 26 February 2027. ``model`` and
    ``tts_model`` default to the APYROBO_OPENAI_STT_MODEL and
    APYROBO_OPENAI_TTS_MODEL environment variables, else whisper-1 and tts-1.
    A failed API call raises OpenAIVoiceError with that context.
    """

    def __init__(self, model: str | None = None, tts_model: str | None = None,
                 tts_voice: str = "alloy", api_key: str | None = None) -> None:
        self._model = model or _default_openai_stt_model()
        self._tts_model = tts_model or _default_openai_tts_model()
        self._tts_voice = tts_voice
        self._api_key = api_key
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            import openai
            kwargs: dict[str, Any] = {}
            if self._api_key:
                kwargs["api_key"] = self._api_key
            self._client = openai.OpenAI(**kwargs)
        return self._client

    def listen(self, timeout_s: float = 5.0) -> str:
        """Record audio and transcribe via OpenAI Whisper API."""
        import numpy as np
        import sounddevice as sd

        sample_rate = 16000
        audio = sd.rec(
            int(timeout_s * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
        )
        sd.wait()

        # Convert to WAV bytes for the API
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(audio.tobytes())
        buf.seek(0)
        buf.name = "audio.wav"

        client = self._get_client()
        try:
            transcript = client.audio.transcriptions.create(
                model=self._model,
                file=buf,
            )
        except Exception as exc:
            raise OpenAIVoiceError(
                _openai_transcription_failed(exc, self._model)
            ) from exc
        text = transcript.text.strip()
        logger.info("OpenAIVoiceAdapter.listen: %r", text)
        return text

    def listen_from_file(self, audio_path: str) -> str:
        """Transcribe from an audio file via OpenAI API."""
        client = self._get_client()
        with open(audio_path, "rb") as f:
            try:
                transcript = client.audio.transcriptions.create(
                    model=self._model,
                    file=f,
                )
            except Exception as exc:
                raise OpenAIVoiceError(
                    _openai_transcription_failed(exc, self._model)
                ) from exc
        return transcript.text.strip()

    def speak(self, text: str) -> None:
        """Synthesize speech via OpenAI TTS API and play it."""
        client = self._get_client()
        try:
            response = client.audio.speech.create(
                model=self._tts_model,
                voice=self._tts_voice,
                input=text,
            )
        except Exception as exc:
            raise OpenAIVoiceError(
                _openai_speech_failed(exc, self._tts_model)
            ) from exc

        # Write to temp file and play
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            f.write(response.content)
            tmp_path = f.name

        import subprocess
        try:
            subprocess.run(["ffplay", "-nodisp", "-autoexit", tmp_path],
                           capture_output=True, timeout=30)
        except FileNotFoundError:
            # Fallback to aplay (requires wav conversion)
            logger.warning("ffplay not found; audio saved to %s", tmp_path)
        finally:
            import os
            os.unlink(tmp_path)

    def is_available(self) -> bool:
        try:
            import openai  # noqa: F401
            return True
        except ImportError:
            return False


# ---------------------------------------------------------------------------
# MockVoiceAdapter — for testing
# ---------------------------------------------------------------------------

class MockVoiceAdapter(VoiceAdapter):
    """
    Deterministic voice adapter for testing.

    Returns pre-configured responses for listen() and records speak() calls.

    Args:
        responses:       Alias for ``listen_responses`` (legacy name).
        listen_responses: Ordered list of strings returned by successive
                          ``listen()`` calls.  Cycles when exhausted.
    """

    def __init__(
        self,
        responses: list[str] | None = None,
        listen_responses: list[str] | None = None,
    ) -> None:
        src = listen_responses if listen_responses is not None else responses
        self._responses = list(src or [])
        self._response_idx = 0
        self.spoken: list[str] = []

    @property
    def listen_responses(self) -> list[str]:
        return self._responses

    def listen(self, timeout_s: float = 5.0) -> str:
        if not self._responses:
            return ""
        text = self._responses[self._response_idx % len(self._responses)]
        self._response_idx += 1
        return text

    def speak(self, text: str) -> None:
        self.spoken.append(text)
        logger.info("MockVoiceAdapter.speak: %r", text)

    def is_available(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# Spec-named aliases
# ---------------------------------------------------------------------------

class WhisperVoiceAdapter(WhisperAdapter):
    """Alias for WhisperAdapter — STT via openai-whisper, TTS via piper."""

    def __init__(self, model: str = "base", device: str | None = None) -> None:
        super().__init__(model_size=model, device=device)


class PiperVoiceAdapter(PiperAdapter):
    """Alias for PiperAdapter — lightweight offline TTS via piper-tts.

    Args:
        model_path: Path to the piper .onnx model file (passed as --model to
                    the piper subprocess).  Pass ``None`` to use the system
                    default voice.
    """

    def __init__(self, model_path: str | None = None) -> None:
        super().__init__(voice=model_path)


# ---------------------------------------------------------------------------
# VoiceAgent — STT → plan → execute → TTS in one call
# ---------------------------------------------------------------------------

class VoiceAgent:
    """
    End-to-end voice interface: transcribe → plan → execute → speak result.

    Works with any VoiceAdapter for STT and TTS, and any Agent + Robot for
    task planning and execution.  All backends can be mocked for testing.

    Usage::

        from apyrobo.voice import VoiceAgent, WhisperAdapter, PiperAdapter, MockVoiceAdapter
        from apyrobo.skills.agent import Agent

        # Production: whisper STT + piper TTS
        va = VoiceAgent(
            agent=Agent(provider="rule"),
            robot=robot,
            stt=WhisperAdapter(),
            tts=PiperAdapter(),
        )
        summary = va.run("path/to/command.wav")

        # Testing: fully mocked
        va = VoiceAgent(
            agent=Agent(provider="rule"),
            robot=robot,
            stt=MockVoiceAdapter(responses=["navigate to (1.0, 2.0)"]),
            tts=MockVoiceAdapter(),
        )
        summary = va.run()  # uses stt.listen()
    """

    def __init__(
        self,
        agent: Any,
        robot: Any,
        stt: VoiceAdapter,
        tts: VoiceAdapter | None = None,
        safety_policy: Any = None,
        robot_uri: str | None = None,
    ) -> None:
        self._agent = agent
        self._robot_uri = robot_uri
        # Every task runs through a SafetyEnforcer (see _through_enforcer).
        self._robot = _through_enforcer(robot, safety_policy)
        self._stt = stt
        self._tts = tts if tts is not None else MockVoiceAdapter()

    def run(self, audio_input: bytes | str | None = None) -> str:
        """
        STT → plan → execute → TTS.

        Args:
            audio_input:
                ``str``   — file path; passed to ``stt.transcribe()`` if available,
                            else ``stt.listen_from_file()``.
                ``bytes`` — raw audio bytes; passed to ``stt.transcribe()``.
                ``None``  — use ``stt.listen()`` (live microphone).

        Returns:
            Human-readable summary of the execution result (also spoken via TTS).
        """
        text = self._transcribe(audio_input)
        if not text:
            return ""

        result = _run_task(self._agent, self._robot, text, self._robot_uri)
        summary = (
            f"Task {result.status}: "
            f"{result.steps_completed}/{result.steps_total} steps completed"
        )
        if result.error:
            summary += f". Error: {result.error}"

        self._tts.speak(summary)
        logger.info("VoiceAgent.run: %r → %r", text, summary)
        return summary

    def _transcribe(self, audio_input: bytes | str | None) -> str:
        if audio_input is None:
            return self._stt.listen()
        if hasattr(self._stt, "transcribe"):
            return self._stt.transcribe(audio_input)
        if isinstance(audio_input, str) and hasattr(self._stt, "listen_from_file"):
            return self._stt.listen_from_file(audio_input)
        return self._stt.listen()


# ---------------------------------------------------------------------------
# voice_loop — interactive listen-plan-execute-speak cycle
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Config-based STT/TTS adapter (ROS 2 / dataclass API)
# ---------------------------------------------------------------------------

from dataclasses import dataclass, field


@dataclass
class VoiceConfig:
    stt_backend: str = "stub"  # "whisper" | "openai" | "stub"
    tts_backend: str = "stub"  # "piper" | "openai" | "stub"
    language: str = "en"
    whisper_model: str = "base"
    openai_api_key: str = ""
    # Default to APYROBO_OPENAI_STT_MODEL / APYROBO_OPENAI_TTS_MODEL, else
    # whisper-1 (shut down 26 February 2027) and tts-1 (6 January 2027).
    openai_stt_model: str = ""
    openai_tts_model: str = ""


@dataclass
class TranscriptionResult:
    text: str
    confidence: float
    language: str
    duration_ms: float
    # Why the backend returned nothing, when it failed; empty otherwise.
    error: str = ""


@dataclass
class SynthesisResult:
    audio_bytes: bytes
    duration_ms: float
    text: str
    # Why the backend returned no audio, when it failed; empty otherwise.
    error: str = ""


class SpeechAdapter:
    """Config-driven STT/TTS adapter.  Uses stubs when backends are absent."""

    def __init__(self, config: VoiceConfig | None = None) -> None:
        self.config = config or VoiceConfig()

    def transcribe(self, audio_bytes: bytes) -> TranscriptionResult:
        if self.config.stt_backend == "openai" and self.config.openai_api_key:
            return self._transcribe_openai(audio_bytes)
        return TranscriptionResult(
            text="stub transcription",
            confidence=1.0,
            language=self.config.language,
            duration_ms=0.0,
        )

    def _transcribe_openai(self, audio_bytes: bytes) -> TranscriptionResult:
        import io
        stt_model = self.config.openai_stt_model or _default_openai_stt_model()
        try:
            import openai as _openai
            client = _openai.OpenAI(api_key=self.config.openai_api_key)
            buf = io.BytesIO(audio_bytes)
            buf.name = "audio.wav"
            result = client.audio.transcriptions.create(
                model=stt_model, file=buf, language=self.config.language
            )
            return TranscriptionResult(
                text=result.text.strip(),
                confidence=1.0,
                language=self.config.language,
                duration_ms=0.0,
            )
        except Exception as exc:
            if isinstance(exc, ImportError):
                message = (f"OpenAI transcription needs the openai package ({exc}); "
                           "install it with: pip install openai")
            else:
                message = _openai_transcription_failed(exc, stt_model)
            logger.warning("%s", message)
            return TranscriptionResult(
                text="", confidence=0.0,
                language=self.config.language, duration_ms=0.0,
                error=message,
            )

    def synthesize(self, text: str) -> SynthesisResult:
        if self.config.tts_backend == "openai" and self.config.openai_api_key:
            return self._synthesize_openai(text)
        return SynthesisResult(audio_bytes=b"", duration_ms=0.0, text=text)

    def _synthesize_openai(self, text: str) -> SynthesisResult:
        tts_model = self.config.openai_tts_model or _default_openai_tts_model()
        try:
            import openai as _openai
            client = _openai.OpenAI(api_key=self.config.openai_api_key)
            response = client.audio.speech.create(
                model=tts_model, voice="alloy", input=text
            )
            return SynthesisResult(
                audio_bytes=response.content, duration_ms=0.0, text=text
            )
        except Exception as exc:
            if isinstance(exc, ImportError):
                message = (f"OpenAI synthesis needs the openai package ({exc}); "
                           "install it with: pip install openai")
            else:
                message = _openai_speech_failed(exc, tts_model)
            logger.warning("%s", message)
            return SynthesisResult(
                audio_bytes=b"", duration_ms=0.0, text=text, error=message,
            )

    def transcribe_file(self, path: str) -> TranscriptionResult:
        with open(path, "rb") as fh:
            return self.transcribe(fh.read())

    def is_available(self) -> bool:
        if self.config.stt_backend == "stub" or self.config.tts_backend == "stub":
            return True
        if self.config.stt_backend == "openai" or self.config.tts_backend == "openai":
            try:
                import openai  # noqa: F401
                return True
            except ImportError:
                return False
        return True


class StubVoiceAdapter(SpeechAdapter):
    """Deterministic adapter for testing — never touches external services."""

    _STUB_TEXT = "hello robot"
    _STUB_AUDIO = b"\x00\x01\x02\x03"

    def __init__(self) -> None:
        super().__init__(VoiceConfig(stt_backend="stub", tts_backend="stub"))

    def transcribe(self, audio_bytes: bytes) -> TranscriptionResult:
        return TranscriptionResult(
            text=self._STUB_TEXT,
            confidence=1.0,
            language="en",
            duration_ms=10.0,
        )

    def synthesize(self, text: str) -> SynthesisResult:
        return SynthesisResult(
            audio_bytes=self._STUB_AUDIO, duration_ms=10.0, text=text
        )

    def is_available(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# voice_loop — interactive listen-plan-execute-speak cycle
# ---------------------------------------------------------------------------

def voice_loop(
    agent: Any,
    robot: Any,
    adapter: VoiceAdapter,
    max_turns: int | None = None,
    on_listen: Any = None,
    on_result: Any = None,
    safety_policy: Any = None,
    robot_uri: str | None = None,
) -> list[dict[str, Any]]:
    """
    Run a voice interaction loop: listen -> plan+execute -> speak result.

    Args:
        agent: Agent instance for planning/execution
        robot: Robot instance
        adapter: VoiceAdapter for STT/TTS
        max_turns: Maximum number of listens (None = infinite); a listen
            that hears nothing counts toward it but adds no turn record
        on_listen: Optional callback(text) after transcription
        on_result: Optional callback(result) after execution
        safety_policy: SafetyPolicy or registered policy name every task is
            enforced with (None = "default"); a robot that is already a
            SafetyEnforcer is used as it is
        robot_uri: The robot's URI, named in a refusal (None = its robot_id)

    With the rule planner, a task it would drop part of, or not read, is not
    run: its turn's result is "failed" with the reason, as ``apyrobo mcp``
    refuses it.

    Returns:
        List of turn records: [{"input": str, "result": TaskResult, "summary": str}]
    """
    robot = _through_enforcer(robot, safety_policy)
    turns: list[dict[str, Any]] = []
    turn_count = 0

    while max_turns is None or turn_count < max_turns:
        # Listen
        text = adapter.listen()
        if not text:
            # Nothing heard (silence, or STT returned ""): still a turn, so
            # max_turns ends the loop instead of listening forever.
            turn_count += 1
            continue

        if on_listen:
            on_listen(text)

        # Check for stop commands
        if text.strip().lower() in ("stop", "quit", "exit", "bye"):
            adapter.speak("Goodbye.")
            break

        # Execute
        result = _run_task(agent, robot, text, robot_uri)
        summary = f"Task {result.status.value}: {result.steps_completed}/{result.steps_total} steps completed"
        if result.error:
            summary += f". Error: {result.error}"

        if on_result:
            on_result(result)

        # Speak result
        adapter.speak(summary)

        turns.append({
            "input": text,
            "result": result,
            "summary": summary,
        })
        turn_count += 1

    return turns
