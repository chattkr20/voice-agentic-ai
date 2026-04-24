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

SAMPLE_RATE = 16000
BLOCK_SECONDS = 0.25
DEFAULT_MODEL = "small"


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
        silence_threshold: float,
        silence_seconds: float,
        min_phrase_seconds: float,
        show_sql: bool,
    ) -> None:
        self.model = model
        self.client = client
        self.silence_threshold = silence_threshold
        self.silence_seconds = silence_seconds
        self.min_phrase_seconds = min_phrase_seconds
        self.show_sql = show_sql
        self.audio_q: queue.Queue[npt.NDArray[np.float32]] = queue.Queue()

    def callback(
        self,
        indata: npt.NDArray[np.float32],
        frames: int,
        time_info: dict[str, float],
        status: sd.CallbackFlags,
    ) -> None:
        if status:
            print(status, file=sys.stderr)
        self.audio_q.put(indata.copy())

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

    async def run(self) -> None:
        print("Listening. Ask an LMS question, then pause. Press Ctrl+C to stop.\n")

        phrase_chunks: list[npt.NDArray[np.float32]] = []
        speaking = False
        last_voice_time = 0.0
        blocksize = int(SAMPLE_RATE * BLOCK_SECONDS)

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=blocksize,
            callback=self.callback,
        ):
            while True:
                chunk = await asyncio.to_thread(self.audio_q.get)
                now = time.monotonic()
                rms = float(np.sqrt(np.mean(np.square(chunk))))

                if rms >= self.silence_threshold:
                    speaking = True
                    last_voice_time = now
                    phrase_chunks.append(chunk)
                    continue

                if speaking:
                    phrase_chunks.append(chunk)

                silence_elapsed = now - last_voice_time
                if speaking and silence_elapsed >= self.silence_seconds:
                    speaking = False
                    audio = np.concatenate(phrase_chunks, axis=0)
                    phrase_chunks = []

                    duration = len(audio) / SAMPLE_RATE
                    if duration < self.min_phrase_seconds:
                        continue

                    question = self.transcribe(audio)
                    if not question:
                        continue

                    print(f"[You] {question}")
                    sql, raw_data, answer = await ask_lms(self.client, question)

                    if self.show_sql:
                        print(f"[SQL] {sql}")
                        print(f"[Raw] {raw_data}")
                    print(f"[LMS] {answer}\n")


async def async_main(args: argparse.Namespace) -> None:
    model = whisper.load_model(args.model)
    client = MCPClient()

    try:
        await client.connect_to_server(str(LMS_DIR / "server.py"))
        agent = VoiceLMSAgent(
            model=model,
            client=client,
            silence_threshold=args.silence_threshold,
            silence_seconds=args.silence_seconds,
            min_phrase_seconds=args.min_phrase_seconds,
            show_sql=args.show_sql,
        )
        await agent.run()
    finally:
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
    return parser.parse_args()


if __name__ == "__main__":
    try:
        asyncio.run(async_main(parse_args()))
    except KeyboardInterrupt:
        print("\nStopped.")
