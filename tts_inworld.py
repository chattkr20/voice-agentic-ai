"""Inworld TTS client + local speaker, shared by the terminal agent and the Streamlit app.

Smoke test:  python tts_inworld.py "Alice Johnson is taught by Dr. Smith." [--out answer.wav]
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import re
import socket
import threading
import time
import unicodedata
import wave
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import requests

ROOT = Path(__file__).resolve().parent
ENV_FILES = (ROOT / ".env", ROOT / "MCP_LMS" / "MCP_Complete_Final" / ".env")

API_BASE = "https://api.inworld.ai/tts/v1"
SYNC_URL = f"{API_BASE}/voice"
STREAM_URL = f"{API_BASE}/voice:stream"

DEFAULT_VOICE = "Ashley"
DEFAULT_MODEL = "inworld-tts-2"
DEFAULT_SAMPLE_RATE = 24000
MIN_SAMPLE_RATE, MAX_SAMPLE_RATE = 8000, 48000   # accepted by audioConfig.sampleRateHertz
MIN_SPEAKING_RATE, MAX_SPEAKING_RATE = 0.5, 1.5
MAX_UNITS = 1500              # API limits: 2,000 (voice) / 4,000 (voice:stream) UTF-16 units
TIMEOUT = (5, 30)             # (connect, read) seconds
AUTH_STATUSES = {401, 402, 403}
SLICE_SECONDS = 0.05          # playback write size; bounds how long stop() waits on the device

FALLBACK_SPEECH = "Sorry, I couldn't get an answer to that."


def load_env_files() -> None:
    """Load repo-root .env, then the MCP folder .env; real environment variables always win."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    for path in ENV_FILES:
        if path.is_file():
            load_dotenv(path, override=False)


load_env_files()


class TTSError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, retryable: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable


class TTSAuthError(TTSError):
    """401/402/403: the key, its permissions or the plan is wrong; retrying will not help."""


# ── configuration ─────────────────────────────────────────────────────────────

def normalize_api_key(raw: str | None) -> str | None:
    """Accept the Portal's Base64 credential as-is; tolerate quotes, 'Basic ' and raw 'id:secret'."""
    if raw is None:
        return None
    key = raw.strip().strip("'\"").strip()
    key = re.sub(r"^basic(?:\s+|$)", "", key, flags=re.I)
    if not key:
        return None
    if ":" in key:  # Base64 never contains ':', so this is a raw id:secret pair
        key = base64.b64encode(key.encode("utf-8")).decode("ascii")
    return key


def auth_header(api_key: str) -> str:
    return f"Basic {normalize_api_key(api_key)}"


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _env_number(name: str, default: float, cast: Callable[[str], Any]) -> Any:
    try:
        return cast(os.environ[name].strip())
    except (KeyError, ValueError):
        return default


def _normalization(value: str | None) -> str | None:
    value = (value or "ON").strip().upper()
    if value in {"ON", "OFF"}:
        return value
    if value in {"AUTO", "UNSPECIFIED", "APPLY_TEXT_NORMALIZATION_UNSPECIFIED"}:
        return None  # omit the field and let the server decide
    return "ON"


def _output_device(value: str | int | None) -> str | int | None:
    if isinstance(value, str):
        value = value.strip()
        return int(value) if value.isdigit() else (value or None)
    return value


@dataclass(frozen=True)
class TTSConfig:
    api_key: str | None = field(default=None, repr=False)
    enabled: bool = True
    voice_id: str = DEFAULT_VOICE
    model_id: str = DEFAULT_MODEL
    sample_rate: int = DEFAULT_SAMPLE_RATE
    speaking_rate: float = 1.0
    normalization: str | None = "ON"
    output_device: str | int | None = None

    @classmethod
    def from_env(cls, **overrides: Any) -> TTSConfig:
        """Read INWORLD_* variables; keyword overrides (e.g. CLI flags) win unless they are None."""
        config = cls(
            api_key=os.getenv("INWORLD_API_KEY"),
            enabled=_env_flag("INWORLD_TTS_ENABLED", True),
            voice_id=(os.getenv("INWORLD_TTS_VOICE") or DEFAULT_VOICE).strip(),
            model_id=(os.getenv("INWORLD_TTS_MODEL") or DEFAULT_MODEL).strip(),
            sample_rate=_env_number("INWORLD_TTS_SAMPLE_RATE", DEFAULT_SAMPLE_RATE, int),
            speaking_rate=_env_number("INWORLD_TTS_SPEAKING_RATE", 1.0, float),
            normalization=os.getenv("INWORLD_TTS_NORMALIZATION"),
            output_device=os.getenv("INWORLD_TTS_OUTPUT_DEVICE"),
        )
        config = replace(config, **{k: v for k, v in overrides.items() if v is not None})
        return replace(
            config,
            api_key=normalize_api_key(config.api_key),
            sample_rate=min(MAX_SAMPLE_RATE, max(MIN_SAMPLE_RATE, int(config.sample_rate))),
            speaking_rate=min(MAX_SPEAKING_RATE, max(MIN_SPEAKING_RATE, float(config.speaking_rate))),
            normalization=_normalization(config.normalization),
            output_device=_output_device(config.output_device),
        )

    @property
    def available(self) -> bool:
        return self.enabled and bool(self.api_key)


# ── text preparation ──────────────────────────────────────────────────────────

_ERROR_ANSWER = re.compile(r"^\s*(?:lms\s+)?error\s*(?::|generating\b)", re.I)
_CODE_FENCE = re.compile(r"```.*?```", re.S)
_INLINE_CODE = re.compile(r"`([^`]*)`")
_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_URL = re.compile(r"\b(?:https?://|www\.)[^\s<>()\[\]]*[^\s<>()\[\].,;:!?'\"]")
_RULE_LINE = re.compile(r"^[\s|:*_=-]*[-*_=]{3,}[\s|:*_=-]*$")
_LINE_MARKER = re.compile(r"^(?:#{1,6}\s+|>+\s+|[-*+•]\s+|\d+[.)]\s+)+")
_BOLD = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*")
_UNDER_BOLD = re.compile(r"(?<!\w)__(?=\S)(.+?)(?<=\S)__(?!\w)")
_STRIKE = re.compile(r"~~(?=\S)(.+?)(?<=\S)~~")
_ITALIC = re.compile(r"(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])")
_BRACKETED_ADDRESS = re.compile(r"<((?:mailto:)?[^<>\s]+@[^<>\s]+)>")
_TAG = re.compile(r"<!--.*?-->|</?[A-Za-z][^<>]*>", re.S)
_ZERO_WIDTH = {"‍", "︎", "️"}


def is_error_answer(text: str) -> bool:
    """True for the 'Error: ...' / 'Error generating ...' strings server.py returns on failure."""
    return bool(_ERROR_ANSWER.match(text))


def _strip_emoji(text: str) -> str:
    return "".join(
        ch for ch in text
        if not (
            ch in _ZERO_WIDTH
            or 0x1F3FB <= ord(ch) <= 0x1F3FF  # skin-tone modifiers
            or (ord(ch) >= 0x2190 and unicodedata.category(ch) == "So")
        )
    )


def _clean_line(line: str) -> str:
    line = line.strip()
    if not line or _RULE_LINE.match(line):
        return ""
    if line.startswith("|") or line.endswith("|"):  # markdown table row
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        line = ", ".join(cell for cell in cells if cell)
    return _LINE_MARKER.sub("", line).strip()


def clean_for_speech(text: str) -> str:
    """Turn LLM/DB text into plain speakable text (no markdown, steering tags or SSML)."""
    text = text.replace("\r\n", "\n")
    text = _CODE_FENCE.sub(" ", text)
    text = _INLINE_CODE.sub(r"\1", text)
    text = _IMAGE.sub(r"\1", text)
    text = _LINK.sub(r"\1", text)
    text = _URL.sub("link", text)

    lines = [line for line in (_clean_line(raw) for raw in text.split("\n")) if line]
    if len(lines) > 1:
        lines = [line if line[-1] in ".!?,;:" else f"{line}." for line in lines]
    text = " ".join(lines)

    text = _BOLD.sub(r"\1", text)
    text = _UNDER_BOLD.sub(r"\1", text)
    text = _STRIKE.sub(r"\1", text)
    text = _ITALIC.sub(r"\1", text)
    text = re.sub(r"\*{2,}", "", text)
    text = text.replace("|", ", ")

    # TTS-2 reads [..] as steering/non-verbal tags and <..> as SSML: neutralise both.
    text = text.replace("[", "(").replace("]", ")")
    text = _BRACKETED_ADDRESS.sub(r"\1", text)
    text = _TAG.sub(" ", text)
    text = text.replace("<=", " less than or equal to ").replace(">=", " greater than or equal to ")
    text = text.replace("<", " less than ").replace(">", " greater than ")

    text = _strip_emoji(text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r",(?:\s*,)+", ",", text)
    return text.strip(" ,;")


def speakable_text(answer: str | None) -> str:
    """Text to send to TTS: cleaned answer, or a friendly apology for errors/empty answers."""
    if not answer or is_error_answer(answer):
        return FALLBACK_SPEECH
    cleaned = clean_for_speech(answer)
    return cleaned if re.search(r"\w", cleaned) else FALLBACK_SPEECH


# ── chunking (limits are in UTF-16 code units) ────────────────────────────────

_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")


def utf16_len(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def _pack(pieces: Iterable[str], max_units: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current} {piece}" if current else piece
        if utf16_len(candidate) <= max_units:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return chunks


def _hard_split(word: str, max_units: int) -> list[str]:
    parts: list[str] = []
    current, units = "", 0
    for ch in word:  # code points, so surrogate pairs are never cut
        n = utf16_len(ch)
        if current and units + n > max_units:
            parts.append(current)
            current, units = "", 0
        current += ch
        units += n
    if current:
        parts.append(current)
    return parts


def _split_sentence(sentence: str, max_units: int) -> list[str]:
    words: list[str] = []
    for word in sentence.split():
        words.extend(_hard_split(word, max_units) if utf16_len(word) > max_units else [word])
    return _pack(words, max_units)


def chunk_text(text: str, max_units: int = MAX_UNITS) -> list[str]:
    """Split at sentence boundaries (then words, then characters) so no chunk exceeds max_units."""
    text = text.strip()
    if not text:
        return []
    if utf16_len(text) <= max_units:
        return [text]
    pieces: list[str] = []
    for sentence in _SENTENCE_BREAK.split(text):
        if utf16_len(sentence) <= max_units:
            pieces.append(sentence)
        else:
            pieces.extend(_split_sentence(sentence, max_units))
    return _pack(pieces, max_units)


# ── audio helpers ─────────────────────────────────────────────────────────────

def pcm_to_wav(pcm: bytes, sample_rate: int) -> bytes:
    """Wrap raw 16-bit mono little-endian PCM in a WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return buf.getvalue()


def pcm_duration(pcm: bytes, sample_rate: int) -> float:
    return len(pcm) / (2 * sample_rate)


# ── HTTP client ───────────────────────────────────────────────────────────────

def build_body(text: str, config: TTSConfig, sample_rate: int | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "text": text,
        "voiceId": config.voice_id,
        "modelId": config.model_id,
        "audioConfig": {
            "audioEncoding": "PCM",
            "sampleRateHertz": sample_rate or config.sample_rate,
            "speakingRate": config.speaking_rate,
        },
    }
    if config.normalization:
        body["applyTextNormalization"] = config.normalization
    return body


def _error_message(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return (response.text or "").strip()[:200] or str(response.reason or "no details")
    if isinstance(payload, dict):
        error = payload.get("error") or payload
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])[:200]
    return str(payload)[:200]


def iter_stream_audio(
    lines: Iterable[bytes | str], cancel: threading.Event | None = None
) -> Iterator[bytes]:
    """Decode NDJSON stream lines into int16-aligned PCM, carrying a stray odd byte forward."""
    carry = b""
    for line in lines:
        if cancel is not None and cancel.is_set():
            return
        if not line or not line.strip():
            continue
        try:
            message = json.loads(line)
        except ValueError as exc:
            raise TTSError("Inworld TTS sent a malformed stream line.") from exc
        error = message.get("error")
        if error:
            detail = error.get("message", error) if isinstance(error, dict) else error
            raise TTSError(f"Inworld TTS stream error: {detail}")
        audio_b64 = (message.get("result") or {}).get("audioContent")
        if not audio_b64:
            continue  # usage/timestamp-only message
        data = carry + base64.b64decode(audio_b64)
        cut = len(data) - len(data) % 2
        carry = data[cut:]
        if cut:
            yield data[:cut]


def _close_response(response: requests.Response) -> None:
    """Close a response from any thread, shutting the socket so a blocked read returns now."""
    connection = getattr(response.raw, "_connection", None)
    sock = getattr(connection, "sock", None)
    try:
        if sock is not None:
            sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        response.close()
    except Exception:
        pass


class InworldTTS:
    """Raw REST client: /voice (whole clip) and /voice:stream (NDJSON chunks), PCM output."""

    def __init__(self, config: TTSConfig, session: requests.Session | None = None) -> None:
        if not config.api_key:
            raise TTSError("INWORLD_API_KEY is not set.")
        self.config = config
        self._session = session or requests.Session()  # keep-alive between answers
        self._session.headers.update({
            "Authorization": auth_header(config.api_key),
            "Content-Type": "application/json",
            "Accept": "application/json",
        })
        self._lock = threading.Lock()  # the session is shared across Streamlit sessions
        self._active: requests.Response | None = None

    def _request(self, url: str, body: dict[str, Any], stream: bool) -> requests.Response:
        """Single attempt. Errors carry .retryable for 429/5xx/connection problems."""
        try:
            response = self._session.post(url, json=body, stream=stream, timeout=TIMEOUT)
        except requests.RequestException as exc:
            raise TTSError(
                f"Could not reach Inworld TTS ({type(exc).__name__}).", retryable=True
            ) from exc
        status = response.status_code
        if status == 200:
            return response
        message = _error_message(response)
        response.close()
        if status in AUTH_STATUSES:
            raise TTSAuthError(
                f"Inworld TTS rejected the request (HTTP {status}: {message}). "
                "Check INWORLD_API_KEY (paste the Base64 credential from the Inworld Portal) "
                "and your plan.",
                status,
            )
        raise TTSError(
            f"Inworld TTS HTTP {status}: {message}", status, retryable=status == 429 or status >= 500
        )

    @staticmethod
    def _backoff() -> None:
        time.sleep(random.uniform(0.5, 1.0))

    def stream_pcm(
        self,
        text: str,
        sample_rate: int | None = None,
        cancel: threading.Event | None = None,
    ) -> Iterator[bytes]:
        """Yield PCM as it arrives. One retry, and only before any audio has been yielded."""
        rate = sample_rate or self.config.sample_rate
        retries_left, played = 1, False
        for piece in chunk_text(text):
            while True:
                if cancel is not None and cancel.is_set():
                    return
                try:
                    response = self._request(STREAM_URL, build_body(piece, self.config, rate), True)
                    self._active = response
                    try:
                        for pcm in iter_stream_audio(response.iter_lines(chunk_size=None), cancel):
                            played = True
                            yield pcm
                    except requests.RequestException as exc:
                        if cancel is not None and cancel.is_set():
                            return  # stop() closed the connection under us
                        raise TTSError(
                            f"Inworld TTS stream broke off ({type(exc).__name__}).", retryable=True
                        ) from exc
                    finally:
                        self._active = None
                        response.close()
                    break
                except TTSError as exc:
                    if exc.retryable and not played and retries_left > 0:
                        retries_left -= 1
                        self._backoff()
                        continue
                    raise

    def synthesize_pcm(self, text: str, sample_rate: int | None = None) -> bytes:
        """Non-streaming synthesis of the whole text (chunks concatenated)."""
        rate = sample_rate or self.config.sample_rate
        retries_left = 1
        audio = bytearray()
        for piece in chunk_text(text):
            while True:
                try:
                    with self._lock:
                        response = self._request(SYNC_URL, build_body(piece, self.config, rate), False)
                    try:
                        payload = response.json()
                    except ValueError as exc:
                        raise TTSError("Inworld TTS returned a non-JSON response.") from exc
                    break
                except TTSError as exc:
                    if exc.retryable and not audio and retries_left > 0:
                        retries_left -= 1
                        self._backoff()
                        continue
                    raise
            if not isinstance(payload, dict) or not payload.get("audioContent"):
                error = (payload.get("error") or payload) if isinstance(payload, dict) else {}
                raise TTSError(f"Inworld TTS returned no audio: {error.get('message', 'unknown error')}")
            audio += base64.b64decode(payload["audioContent"])
        if len(audio) % 2:
            del audio[-1]
        return bytes(audio)

    def synthesize_wav(self, text: str, sample_rate: int | None = None) -> bytes:
        rate = sample_rate or self.config.sample_rate
        return pcm_to_wav(self.synthesize_pcm(text, rate), rate)

    def abort(self) -> None:
        """Close the streaming response in flight, if any."""
        response = self._active
        if response is not None:
            _close_response(response)


# ── local playback (terminal) ─────────────────────────────────────────────────

class Speaker:
    """Non-blocking, interruptible playback of spoken answers on the local sound device."""

    def __init__(self, tts: InworldTTS | None, notify: Callable[[str], None] = print) -> None:
        self.tts = tts
        self.output_device = tts.config.output_device if tts else None
        self.muted = False
        self.last_text = ""           # cleaned text of the last answer
        self.last_pcm = b""           # complete audio of the last answer ("repeat" replays it)
        self.last_rate = 0
        self.started_at = 0.0         # monotonic time of the last speak()/replay()
        self.audio_started_at = 0.0   # first audio written to the device (0 until then)
        self.finished_at = 0.0        # playback ended (naturally, stopped or failed)
        self._notify = notify
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._playback_ok = True
        self._rate: int | None = None  # negotiated output rate, also requested from Inworld

    @property
    def available(self) -> bool:
        return self.tts is not None and self._playback_ok

    @property
    def is_speaking(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def speak(self, answer: str) -> bool:
        """Start speaking an answer in the background. Returns False if nothing will play."""
        if self.muted:
            return False
        return self._speak_text(speakable_text(answer))

    def replay(self) -> bool:
        """Play the last answer again, from cached audio when it played to the end."""
        if not self._playback_ok:
            return False
        if self.last_pcm:
            pcm = self.last_pcm
            self._start(lambda cancel, rate: iter([pcm]), rate=self.last_rate)
            return True
        return self._speak_text(self.last_text) if self.last_text else False

    def stop(self) -> None:
        """Stop playback now. Safe to call repeatedly and before anything was spoken."""
        with self._lock:
            thread, self._thread = self._thread, None
            self._cancel.set()
        if self.tts is not None:
            self.tts.abort()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def wait(self, timeout: float | None = None) -> bool:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return not self.is_speaking

    def close(self) -> None:
        self.stop()

    def _speak_text(self, text: str) -> bool:
        if not self.available:
            return False
        tts = self.tts
        self._start(lambda cancel, rate: tts.stream_pcm(text, rate, cancel), text=text)
        return True

    def _start(
        self,
        source: Callable[[threading.Event, int], Iterable[bytes]],
        text: str | None = None,
        rate: int | None = None,
    ) -> None:
        self.stop()
        cancel = threading.Event()
        with self._lock:
            self._cancel = cancel
            if text is not None:
                self.last_text, self.last_pcm = text, b""
            self.started_at = time.monotonic()
            self.audio_started_at = 0.0
            self._thread = threading.Thread(
                target=self._run, args=(source, cancel, rate, text is not None), daemon=True
            )
            self._thread.start()

    def _disable_playback(self, reason: str) -> None:
        if self._playback_ok:
            self._playback_ok = False
            self._notify(
                f"[TTS] Local playback disabled: {reason}. On WSL2 install libportaudio2 and "
                "libasound2-plugins, or set INWORLD_TTS_OUTPUT_DEVICE (see README)."
            )

    def _output_rate(self, sd: Any) -> int:
        """24 kHz if the device takes it; otherwise the device's default rate (no resampling)."""
        if self._rate is None:
            wanted = self.tts.config.sample_rate if self.tts else DEFAULT_SAMPLE_RATE
            try:
                sd.check_output_settings(
                    device=self.output_device, channels=1, dtype="int16", samplerate=wanted
                )
                self._rate = wanted
            except Exception:
                info = sd.query_devices(self.output_device, "output")
                fallback = int(info["default_samplerate"])
                self._rate = min(MAX_SAMPLE_RATE, max(MIN_SAMPLE_RATE, fallback))
                self._notify(f"[TTS] Output device refused {wanted} Hz; using {self._rate} Hz.")
        return self._rate

    def _run(
        self,
        source: Callable[[threading.Event, int], Iterable[bytes]],
        cancel: threading.Event,
        rate: int | None,
        record: bool,
    ) -> None:
        try:
            import sounddevice as sd  # lazy: tests and the Streamlit path never need PortAudio
        except (ImportError, OSError) as exc:
            self._disable_playback(f"sounddevice is unavailable ({exc})")
            if self._cancel is cancel:
                self.finished_at = time.monotonic()
            return

        out = None
        chunks: Iterable[bytes] = ()
        recorded = bytearray()
        complete = False
        try:
            rate = rate or self._output_rate(sd)
            step = max(2, int(rate * SLICE_SECONDS) * 2)
            chunks = source(cancel, rate)
            for pcm in chunks:
                if cancel.is_set():
                    break
                if record:
                    recorded += pcm
                if out is None:
                    out = sd.RawOutputStream(
                        samplerate=rate,
                        channels=1,
                        dtype="int16",
                        device=self.output_device,
                        latency="high",
                    )
                    out.start()
                    self.audio_started_at = time.monotonic()
                for i in range(0, len(pcm), step):
                    if cancel.is_set():
                        break
                    out.write(pcm[i:i + step])
            complete = not cancel.is_set()
        except TTSAuthError as exc:
            self._notify(f"[TTS] {exc} Spoken answers are off for this session.")
            self.tts = None
        except TTSError as exc:
            self._notify(f"[TTS] {exc}")
        except Exception as exc:  # device errors must never kill the agent
            if isinstance(exc, getattr(sd, "PortAudioError", ())):
                self._disable_playback(str(exc))
            else:
                self._notify(f"[TTS] Playback failed: {exc}")
        finally:
            close_source = getattr(chunks, "close", None)
            if close_source is not None:
                close_source()  # closes the HTTP response if we stopped early
            if out is not None:
                try:
                    if cancel.is_set():
                        out.abort()  # drop buffered audio immediately
                    else:
                        out.stop()   # let buffered audio finish
                    out.close()
                except Exception:
                    pass
            if record and complete and recorded:
                self.last_pcm, self.last_rate = bytes(recorded), rate or 0
            if self._cancel is cancel:
                self.finished_at = time.monotonic()


def build_speaker(notify: Callable[[str], None] = print, **overrides: Any) -> Speaker:
    """Speaker from env + overrides; a silent Speaker(None) when TTS is unavailable."""
    config = TTSConfig.from_env(**overrides)
    if not config.api_key:
        notify("[TTS] Spoken answers are off: set INWORLD_API_KEY in .env (see README).")
        return Speaker(None, notify)
    if not config.enabled:
        notify("[TTS] Spoken answers are off (INWORLD_TTS_ENABLED=0).")
        return Speaker(None, notify)
    notify(f"[TTS] Speaking answers with Inworld ({config.model_id}, voice {config.voice_id}).")
    return Speaker(InworldTTS(config), notify)


def main() -> None:
    parser = argparse.ArgumentParser(description="Speak a sentence with Inworld TTS.")
    parser.add_argument("text", help="Text to speak.")
    parser.add_argument("--out", help="Write a WAV file instead of playing through the speakers.")
    args = parser.parse_args()

    config = TTSConfig.from_env()
    if not config.available:
        raise SystemExit("Set INWORLD_API_KEY (and INWORLD_TTS_ENABLED=1) first.")
    tts = InworldTTS(config)
    if args.out:
        Path(args.out).write_bytes(tts.synthesize_wav(speakable_text(args.text)))
        print(f"Wrote {args.out}")
        return
    speaker = Speaker(tts)
    speaker.speak(args.text)
    try:
        speaker.wait()
    except KeyboardInterrupt:
        speaker.stop()


if __name__ == "__main__":
    main()
