from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import queue
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import sounddevice as sd
import whisper
from whisper.model import Whisper

ROOT = Path(__file__).resolve().parent
LMS_DIR = ROOT / "MCP_LMS" / "MCP_Complete_Final"
sys.path.insert(0, str(LMS_DIR))

from client import MCPClient  # noqa: E402
from tts_inworld import FALLBACK_SPEECH, Speaker, build_speaker  # noqa: E402
from voice_commands import (  # noqa: E402
    Command,
    is_echo,
    is_hallucination,
    parse_command,
)

SAMPLE_RATE = 16000
BLOCK_SECONDS = 0.25
DEFAULT_MODEL = "small"
BARGE_IN_GRACE_SECONDS = 0.4   # ignore the first moments of playback (speaker onset)
BARGE_IN_BLOCKS = 2            # consecutive loud blocks needed to interrupt


def text_from_mcp_content(content: Any) -> str:
    if isinstance(content, list) and content:
        first = content[0]
        return getattr(first, "text", str(first)).strip()
    return str(content).strip()


async def ask_lms(client: MCPClient, question: str) -> tuple[str, str, str]:
    sql_resp = await client.call_tool("get_sql_from_prompt", {"p": question})
    sql = (
        text_from_mcp_content(sql_resp)
        .replace("```sql", "")
        .replace("```", "")
        .strip()
    )

    db_resp = await client.call_tool("run_sql_on_csv", {"query": sql})
    raw_data = text_from_mcp_content(db_resp)

    ai_resp = await client.call_tool(
        "ai_response",
        {"question": question, "result": raw_data},
    )
    final_answer = text_from_mcp_content(ai_resp)
    return sql, raw_data, final_answer


class VoiceLMSAgent:
    def __init__(
        self,
        model: Whisper,
        client: MCPClient,
        speaker: Speaker,
        silence_threshold: float,
        silence_seconds: float,
        min_phrase_seconds: float,
        show_sql: bool,
        barge_in: bool,
        barge_threshold: float,
        echo_tail: float,
    ) -> None:
        self.model = model
        self.client = client
        self.speaker = speaker
        self.silence_threshold = silence_threshold
        self.silence_seconds = silence_seconds
        self.min_phrase_seconds = min_phrase_seconds
        self.show_sql = show_sql
        self.barge_in = barge_in
        self.barge_threshold = barge_threshold
        self.echo_tail = echo_tail
        # (capture time, block): gating uses when audio was heard, not when it is processed
        self.audio_q: queue.Queue[tuple[float, npt.NDArray[np.float32]]] = queue.Queue()
        self._barge_blocks: list[tuple[float, npt.NDArray[np.float32]]] = []
        self._barged_playback = -1.0  # started_at of the playback we interrupted

    def callback(
        self,
        indata: npt.NDArray[np.float32],
        frames: int,
        time_info: dict[str, float],
        status: sd.CallbackFlags,
    ) -> None:
        if status:
            print(status, file=sys.stderr)
        self.audio_q.put((time.monotonic(), indata.copy()))

    def transcribe(self, audio: npt.NDArray[np.float32]) -> str:
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            result: dict[str, Any] = self.model.transcribe(
                audio.flatten(),
                language="en",
                fp16=False,
                verbose=None,
                condition_on_previous_text=False,
                beam_size=4,
            )
        return result["text"].strip()

    def drain_audio(self) -> None:
        """Discard queued mic audio (e.g. everything captured while the LMS was thinking)."""
        while True:
            try:
                self.audio_q.get_nowait()
            except queue.Empty:
                return

    def mic_gated(self, captured_at: float) -> bool:
        """Half-duplex: ignore audio heard while speaking or during the echo tail after it."""
        speaker = self.speaker
        if speaker.is_speaking:
            return True
        if self._barged_playback == speaker.started_at:
            return False  # the user interrupted: what follows is their question
        return captured_at < speaker.finished_at + self.echo_tail

    def barge_in_detected(
        self, captured_at: float, chunk: npt.NDArray[np.float32], rms: float
    ) -> bool:
        started = self.speaker.audio_started_at
        if (
            not self.speaker.is_speaking
            or not started
            or captured_at < started + BARGE_IN_GRACE_SECONDS
            or rms < self.barge_threshold
        ):
            self._barge_blocks = []
            return False
        self._barge_blocks.append((captured_at, chunk))
        return len(self._barge_blocks) >= BARGE_IN_BLOCKS

    def handle_command(self, command: Command) -> bool:
        """Act on a spoken command. Returns True when the session should end."""
        speaker = self.speaker
        if command is Command.STOP:
            speaker.stop()
            print("[TTS] Stopped.\n")
        elif command is Command.REPEAT:
            if not speaker.replay():
                print("[TTS] Nothing to repeat.\n")
        elif command is Command.MUTE:
            speaker.stop()
            speaker.muted = True
            print("[TTS] Voice off. Say 'unmute' to hear answers again.\n")
        elif command is Command.UNMUTE:
            speaker.muted = False
            if speaker.available:
                print("[TTS] Voice on.\n")
            else:
                print("[TTS] Voice output is not available (see the notice above).\n")
        elif command is Command.EXIT:
            speaker.stop()
            print("Goodbye.")
            return True
        return False

    async def run(self) -> None:
        print("Listening. Ask an LMS question, then pause. Press Ctrl+C to stop.")
        print("Say 'stop', 'repeat', 'mute', 'unmute' or 'goodbye' at any time.\n")

        phrase_chunks: list[npt.NDArray[np.float32]] = []
        user_speaking = False
        last_voice_time = 0.0
        phrase_started_at = 0.0
        blocksize = int(SAMPLE_RATE * BLOCK_SECONDS)

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=blocksize,
            callback=self.callback,
        ):
            while True:
                captured_at, chunk = await asyncio.to_thread(self.audio_q.get)
                now = captured_at
                rms = float(np.sqrt(np.mean(np.square(chunk))))

                if self.mic_gated(captured_at):
                    if self.barge_in and self.barge_in_detected(captured_at, chunk, rms):
                        self._barged_playback = self.speaker.started_at
                        self.speaker.stop()
                        print("[interrupted]")
                        phrase_chunks = [block for _, block in self._barge_blocks]
                        phrase_started_at = self._barge_blocks[0][0] - BLOCK_SECONDS
                        self._barge_blocks = []
                        user_speaking = True
                        last_voice_time = now
                    else:
                        phrase_chunks, user_speaking = [], False
                    continue

                if rms >= self.silence_threshold:
                    if not user_speaking:
                        phrase_started_at = captured_at - BLOCK_SECONDS
                    user_speaking = True
                    last_voice_time = now
                    phrase_chunks.append(chunk)
                    continue

                if user_speaking:
                    phrase_chunks.append(chunk)

                silence_elapsed = now - last_voice_time
                if user_speaking and silence_elapsed >= self.silence_seconds:
                    user_speaking = False
                    audio = np.concatenate(phrase_chunks, axis=0)
                    phrase_chunks = []

                    duration = len(audio) / SAMPLE_RATE
                    if duration < self.min_phrase_seconds:
                        continue

                    question = self.transcribe(audio)
                    if not question or is_hallucination(question):
                        continue
                    speaker = self.speaker
                    if is_echo(
                        question,
                        speaker.last_text,
                        capture_started_at=phrase_started_at,
                        playback_started_at=speaker.started_at,
                        playback_ended_at=None if speaker.is_speaking else speaker.finished_at,
                    ):
                        continue

                    print(f"[You] {question}")
                    command = parse_command(question)
                    if command is not None:
                        if self.handle_command(command):
                            return
                        continue

                    try:
                        sql, raw_data, answer = await ask_lms(self.client, question)
                    except Exception as exc:
                        print(f"[Error] {exc}\n")
                        self.drain_audio()
                        self.speaker.speak(FALLBACK_SPEECH)
                        continue

                    if self.show_sql:
                        print(f"[SQL] {sql}")
                        print(f"[Raw] {raw_data}")
                    print(f"[LMS] {answer}\n")
                    self.drain_audio()  # one turn at a time: drop audio heard while thinking
                    self.speaker.speak(answer)


async def async_main(args: argparse.Namespace) -> None:
    model = whisper.load_model(args.model)
    client = MCPClient()
    if args.no_tts:
        print("[TTS] Spoken answers are off (--no-tts).")
        speaker = Speaker(None)
    else:
        speaker = build_speaker(
            voice_id=args.voice,
            model_id=args.tts_model,
            speaking_rate=args.speaking_rate,
        )
    barge_threshold = args.barge_threshold
    if barge_threshold is None:
        barge_threshold = max(0.05, 5 * args.silence_threshold)

    try:
        await client.connect_to_server(str(LMS_DIR / "server.py"))
        agent = VoiceLMSAgent(
            model=model,
            client=client,
            speaker=speaker,
            silence_threshold=args.silence_threshold,
            silence_seconds=args.silence_seconds,
            min_phrase_seconds=args.min_phrase_seconds,
            show_sql=args.show_sql,
            barge_in=args.barge_in,
            barge_threshold=barge_threshold,
            echo_tail=args.echo_tail,
        )
        await agent.run()
    finally:
        speaker.close()
        await client.exit_stack.aclose()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask the MCP LMS with live microphone speech."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Whisper model name.")
    parser.add_argument(
        "--silence-threshold",
        type=float,
        default=0.01,
        help="RMS level treated as speech. Increase this in noisy rooms.",
    )
    parser.add_argument(
        "--silence-seconds",
        type=float,
        default=1.0,
        help="Pause length that ends the spoken question.",
    )
    parser.add_argument(
        "--min-phrase-seconds",
        type=float,
        default=1.0,
        help="Ignore shorter audio snippets.",
    )
    parser.add_argument(
        "--show-sql",
        action="store_true",
        help="Print generated SQL and raw DB rows before the final answer.",
    )
    parser.add_argument(
        "--no-tts",
        action="store_true",
        help="Do not speak answers (text only).",
    )
    parser.add_argument(
        "--voice",
        default=None,
        help="Inworld voice ID (default: INWORLD_TTS_VOICE or Ashley).",
    )
    parser.add_argument(
        "--tts-model",
        default=None,
        help="Inworld TTS model (default: INWORLD_TTS_MODEL or inworld-tts-2).",
    )
    parser.add_argument(
        "--speaking-rate",
        type=float,
        default=None,
        help="Speech speed, 0.5-1.5 (default: INWORLD_TTS_SPEAKING_RATE or 1.0).",
    )
    parser.add_argument(
        "--barge-in",
        action="store_true",
        help="Let loud speech interrupt the spoken answer. Use headphones.",
    )
    parser.add_argument(
        "--barge-threshold",
        type=float,
        default=None,
        help="RMS level that interrupts playback (default: max(0.05, 5 x silence threshold)).",
    )
    parser.add_argument(
        "--echo-tail",
        type=float,
        default=0.5,
        help="Seconds of mic audio ignored after an answer finishes playing.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        asyncio.run(async_main(parse_args()))
    except KeyboardInterrupt:
        print("\nStopped.")
