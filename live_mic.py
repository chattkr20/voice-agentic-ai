from __future__ import annotations

import contextlib
import io
import queue
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import numpy.typing as npt
import sounddevice as sd
import whisper
from whisper.model import Whisper

SAMPLE_RATE: int = 16000
CHUNK_SECONDS: int = 3
OVERLAP_SECONDS: int = 1
MODEL_NAME: str = "small"


# ── reusable recording class (used by the Streamlit UI) ──────────────────────

class MicRecorder:
    """Start/stop mic recording; call stop_and_get_audio() to get the numpy array."""

    def __init__(self) -> None:
        self._q: queue.Queue[npt.NDArray[np.float32]] = queue.Queue()
        self._stream: sd.InputStream | None = None

    def _callback(
        self,
        indata: npt.NDArray[np.float32],
        frames: int,
        time_info: Dict[str, float],
        status: sd.CallbackFlags,
    ) -> None:
        self._q.put(indata.copy())

    def start(self) -> None:
        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            callback=self._callback,
        )
        self._stream.start()

    def stop_and_get_audio(self) -> npt.NDArray[np.float32]:
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        chunks: List[npt.NDArray[np.float32]] = []
        while not self._q.empty():
            chunks.append(self._q.get_nowait())
        if not chunks:
            return np.zeros(SAMPLE_RATE, dtype=np.float32)
        return np.concatenate(chunks, axis=0)


# ── hands-free single utterance (used by the Streamlit hands-free mode) ───────

def record_utterance(
    max_wait_seconds: float = 8.0,
    silence_threshold: float = 0.01,
    silence_seconds: float = 1.0,
    min_phrase_seconds: float = 1.0,
    max_phrase_seconds: float = 30.0,
    block_seconds: float = 0.25,
    should_stop: Optional[Callable[[], bool]] = None,
    on_tick: Optional[Callable[[float, bool], None]] = None,
) -> Optional[npt.NDArray[np.float32]]:
    """Listen until one spoken phrase ends (RMS energy VAD, same rules as voice_lms_agent).

    Returns the phrase audio, or None if nobody spoke within max_wait_seconds or
    should_stop() returned True. on_tick(rms, speaking) runs once per block; Streamlit
    uses it to update a placeholder, which is also where a rerun can interrupt us.
    The input stream is always closed on return or exception.
    """
    q: queue.Queue[Tuple[float, npt.NDArray[np.float32]]] = queue.Queue()

    def callback(
        indata: npt.NDArray[np.float32],
        frames: int,
        time_info: Dict[str, float],
        status: sd.CallbackFlags,
    ) -> None:
        q.put((time.monotonic(), indata.copy()))

    phrase_chunks: List[npt.NDArray[np.float32]] = []
    speaking = False
    last_voice_time = 0.0
    started = time.monotonic()

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=int(SAMPLE_RATE * block_seconds),
        callback=callback,
    ):
        while True:
            if should_stop is not None and should_stop():
                return None
            try:
                captured_at, chunk = q.get(timeout=max(1.0, 4 * block_seconds))
            except queue.Empty:  # the mic stopped delivering audio
                if speaking or time.monotonic() - started >= max_wait_seconds:
                    return None
                continue

            rms = float(np.sqrt(np.mean(np.square(chunk))))
            if rms >= silence_threshold:
                speaking = True
                last_voice_time = captured_at
                phrase_chunks.append(chunk)
            elif speaking:
                phrase_chunks.append(chunk)

            if on_tick is not None:
                on_tick(rms, speaking)
            if not speaking and captured_at - started >= max_wait_seconds:
                return None

            phrase_seconds = len(phrase_chunks) * block_seconds
            if speaking and (
                captured_at - last_voice_time >= silence_seconds
                or phrase_seconds >= max_phrase_seconds
            ):
                audio = np.concatenate(phrase_chunks, axis=0)
                if len(audio) / SAMPLE_RATE >= min_phrase_seconds:
                    return audio
                phrase_chunks = []  # too short: a noise blip, keep listening
                speaking = False


def transcribe_audio(model: Whisper, audio: npt.NDArray[np.float32]) -> str:
    """Transcribe a numpy audio array and return the text."""
    with contextlib.redirect_stdout(io.StringIO()):
        result: Dict[str, Any] = model.transcribe(
            audio.flatten(),
            language="en",
            fp16=False,
            verbose=None,
            beam_size=4,
        )
    return result["text"].strip()


# ── standalone terminal loop ──────────────────────────────────────────────────

_audio_q: queue.Queue[npt.NDArray[np.float32]] = queue.Queue()


def _callback(
    indata: npt.NDArray[np.float32],
    frames: int,
    time_info: Dict[str, float],
    status: sd.CallbackFlags,
) -> None:
    if status:
        print(status)
    _audio_q.put(indata.copy())


def main() -> None:
    model: Whisper = whisper.load_model(MODEL_NAME)
    print("Listening... Press Ctrl+C to stop.\n")

    collected: List[npt.NDArray[np.float32]] = []
    needed_samples: int = CHUNK_SECONDS * SAMPLE_RATE
    overlap_samples: int = OVERLAP_SECONDS * SAMPLE_RATE

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        callback=_callback,
    ):
        try:
            while True:
                try:
                    chunk: npt.NDArray[np.float32] = _audio_q.get(timeout=3)
                except queue.Empty:
                    print(
                        "[WARNING] No audio received — check mic permissions "
                        "(System Settings → Privacy & Security → Microphone)."
                    )
                    continue

                collected.append(chunk)
                audio: npt.NDArray[np.float32] = np.concatenate(collected, axis=0)

                if len(audio) >= needed_samples:
                    text = transcribe_audio(model, audio[:needed_samples])
                    if text:
                        print(f"[{time.strftime('%H:%M:%S')}] {text}")
                    tail = audio[-overlap_samples:]
                    collected = [tail.reshape(-1, 1)]

        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()
