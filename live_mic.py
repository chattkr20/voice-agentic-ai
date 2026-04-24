from __future__ import annotations

import contextlib
import io
import queue
import time
from typing import Any, Dict, List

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
