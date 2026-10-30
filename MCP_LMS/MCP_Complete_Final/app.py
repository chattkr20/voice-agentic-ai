import sys
import threading
import time
from pathlib import Path

# make live_mic, tts_inworld and voice_commands importable from the URSA root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import asyncio

import pandas as pd
import streamlit as st
import whisper

from client import MCPClient
from live_mic import MicRecorder, MODEL_NAME, record_utterance, transcribe_audio
from tts_inworld import (
    InworldTTS,
    TTSAuthError,
    TTSConfig,
    TTSError,
    pcm_duration,
    pcm_to_wav,
    speakable_text,
)
from voice_commands import Command, is_echo, is_hallucination, parse_command

HANDS_FREE_MARGIN = 0.8     # seconds to wait after a spoken answer before listening again
HANDS_FREE_MAX_WAIT = 8.0   # each listen gives up after this long without speech, then re-arms

st.set_page_config(page_title="Personal AI-LMS", layout="wide")
st.title("🎓 Agentic Data Retrieval Dashboard")


@st.cache_resource
def load_whisper_model():
    return whisper.load_model(MODEL_NAME)


@st.cache_resource
def get_tts():
    """One Inworld client per server process. The API key never reaches the browser."""
    config = TTSConfig.from_env()
    return InworldTTS(config) if config.available else None


@st.cache_data(show_spinner=False, max_entries=32)
def synthesize_speech(text, voice_id, model_id, speaking_rate, sample_rate):
    """PCM for `text`. Every setting that changes the audio is part of the cache key,
    so reruns and repeats never re-bill the same answer."""
    return get_tts().synthesize_pcm(text, sample_rate)


class LMSConnection:
    """One MCP server process shared by every query.

    asyncio.run() would close the session after each query, so the session lives on
    its own event loop in a background thread and tool calls are submitted to it.
    """

    def __init__(self, server_script):
        self.server_script = server_script
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self.client = None
        self._stop = None
        self._task = None
        self._lock = asyncio.Lock()
        # start the server now so the first query doesn't wait for it
        asyncio.run_coroutine_threadsafe(self._ensure_client(), self.loop)

    async def _hold_session(self, ready, stop):
        # stdio_client's cancel scopes must be exited by the task that entered them
        client = MCPClient()
        try:
            await client.connect_to_server(self.server_script)
            ready.set_result(client)
            await stop.wait()
        except Exception as e:
            if not ready.done():
                ready.set_exception(e)
        finally:
            await client.exit_stack.aclose()

    async def _ensure_client(self, replace=None):
        async with self._lock:
            if self.client is None or self.client is replace:
                if self._stop is not None:
                    self._stop.set()
                self.client = None
                self._stop = asyncio.Event()
                ready = self.loop.create_future()
                self._task = self.loop.create_task(self._hold_session(ready, self._stop))
                self.client = await ready
            return self.client

    async def _call_tool(self, tool_name, tool_args):
        client = await self._ensure_client()
        try:
            return await client.call_tool(tool_name, tool_args)
        except Exception:
            # the server process died or its pipe broke: start a fresh one and retry once
            client = await self._ensure_client(replace=client)
            return await client.call_tool(tool_name, tool_args)

    def call_tool(self, tool_name, tool_args):
        return asyncio.run_coroutine_threadsafe(self._call_tool(tool_name, tool_args), self.loop).result()


@st.cache_resource
def get_lms():
    return LMSConnection("server.py")


def run_lms_interaction(user_query, answer_model="gemini"):
    lms = get_lms()
    sql_resp = lms.call_tool("get_sql_from_prompt", {"p": user_query})
    query = sql_resp[0].text.strip().replace("```sql", "").replace("```", "").strip()
    db_resp = lms.call_tool("run_sql_on_csv", {"query": query})
    raw_data = db_resp[0].text
    ai_resp = lms.call_tool("ai_response", {"question": user_query, "result": raw_data,
                                            "sql": query, "answer_model": answer_model})
    final_answer = ai_resp[0].text if isinstance(ai_resp, list) else ai_resp
    return query, raw_data, final_answer


tts = get_tts()

# session state defaults
defaults = {
    "recording": False,
    "recorder": None,
    "lms_query": "",
    "pending_query": None,     # voice input lands here; copied into lms_query before the widget exists
    "last_result": None,       # {"query", "sql", "raw", "final"} or {"query", "error"}
    "last_spoken": "",         # text that was sent to TTS for last_result
    "last_pcm": None,          # its audio (raw PCM); replay never calls the API again
    "last_rate": 24000,
    "autoplay_pending": False,
    "replay_nonce": 0,
    "audio_stopped": False,
    "tts_blocked": None,       # set after a 401/402/403: voice is off for this session
    "tts_on": tts is not None,
    "hands_free": False,
    "local_answers": False,    # phrase non-template answers with the local model instead of Gemini
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# widget keys can only be written before their widget is drawn, so voice input and
# voice commands leave requests here for the next run
if st.session_state.pending_query is not None:
    st.session_state.lms_query = st.session_state.pending_query
    st.session_state.pending_query = None
    st.session_state.auto_submit = True
if "pending_tts_on" in st.session_state:
    st.session_state.tts_on = st.session_state.pop("pending_tts_on")
if st.session_state.pop("pending_hands_free_off", False):
    st.session_state.hands_free = False
flash = st.session_state.pop("flash", None)
if flash:
    st.toast(flash)


def replay_answer():
    st.session_state.replay_nonce += 1
    st.session_state.autoplay_pending = True
    st.session_state.audio_stopped = False


def stop_answer():
    st.session_state.audio_stopped = True
    st.session_state.autoplay_pending = False


def speak_in_browser(text):
    """Synthesize `text` and queue it to autoplay once in this run."""
    config = tts.config
    try:
        pcm = synthesize_speech(
            text, config.voice_id, config.model_id, config.speaking_rate, config.sample_rate
        )
    except TTSAuthError as e:
        st.session_state.tts_blocked = f"Voice is off for this session: {e}"
        st.session_state.tts_notice = st.session_state.tts_blocked
        return
    except TTSError as e:
        st.session_state.tts_notice = f"Could not synthesize speech: {e}"
        return
    st.session_state.last_spoken = text
    st.session_state.last_pcm = pcm
    st.session_state.last_rate = config.sample_rate
    st.session_state.autoplay_pending = True


def answer_query(query, speak):
    with st.spinner("Querying LMS Server..."):
        try:
            answer_model = "local" if st.session_state.local_answers else "gemini"
            sql, raw, final = run_lms_interaction(query, answer_model)
            result = {"query": query, "sql": sql, "raw": raw, "final": final}
        except Exception as e:
            result = {"query": query, "error": str(e)}
    st.session_state.last_result = result
    st.session_state.last_spoken = ""
    st.session_state.last_pcm = None
    st.session_state.replay_nonce = 0
    st.session_state.audio_stopped = False
    if speak:
        # "Error..." answers and LMS failures are spoken as a short apology
        final = result.get("final")
        with st.spinner("Generating speech..."):
            speak_in_browser(speakable_text(None if final is None else str(final)))


tts_ready = tts is not None and not st.session_state.tts_blocked

# --- Sidebar: voice settings ---
with st.sidebar:
    st.subheader("🔊 Voice")
    st.toggle("Read answers aloud", key="tts_on", disabled=not tts_ready)
    if tts is None:
        st.caption("Set INWORLD_API_KEY in .env to hear answers (see README).")
    elif st.session_state.tts_blocked:
        st.caption(st.session_state.tts_blocked)
    else:
        st.caption(f"Inworld {tts.config.model_id}, voice {tts.config.voice_id}")
    st.toggle(
        "🙌 Hands-free mode",
        key="hands_free",
        help="Listens for a question, runs it, speaks the answer, then listens again.",
    )
    if st.session_state.hands_free:
        st.caption("Ask a question and pause. Say 'repeat', 'stop', 'mute', 'unmute' or 'goodbye'.")

    st.subheader("🧠 Answers")
    st.toggle(
        "Phrase answers with local model",
        key="local_answers",
        help="Uses Qwen2.5-0.5B on this computer instead of Gemini to word answers. "
             "Questions that match a template always get a fixed answer either way.",
    )
    if st.session_state.local_answers:
        st.caption("Slow: roughly 5–17 s per answer on this machine. Falls back to Gemini "
                   "when its sentence fails the checks.")
    else:
        st.caption("Gemini words answers to questions without a template.")

speak_answers = st.session_state.tts_on and tts_ready

# --- Main UI ---
col_input, col_mic = st.columns([9, 1])

with col_mic:
    st.write("")  # vertical alignment nudge
    if not st.session_state.recording:
        hands_free = st.session_state.hands_free
        if st.button(
            "🎤",
            help="Turn off hands-free mode to record manually" if hands_free else "Click to start recording",
            disabled=hands_free,
        ):
            recorder = MicRecorder()
            recorder.start()
            st.session_state.recorder = recorder
            st.session_state.recording = True
            st.rerun()
    else:
        st.markdown("🔴 **rec**")
        if st.button("⏹", help="Click to stop and transcribe"):
            recorder: MicRecorder = st.session_state.recorder
            audio = recorder.stop_and_get_audio()
            st.session_state.recorder = None
            st.session_state.recording = False
            with st.spinner("Transcribing..."):
                model = load_whisper_model()
                text = transcribe_audio(model, audio)
            if text:
                st.session_state.pending_query = text  # runs automatically on the next run
            st.rerun()

with col_input:
    user_query = st.text_input(
        "Ask your LMS",
        key="lms_query",
        placeholder="e.g., Which instructor is teaching Alice Johnson? (or use 🎤)",
    )

hands_free_status = st.empty()

auto_submit = st.session_state.pop("auto_submit", False)
if (st.button("Run Query") or auto_submit) and user_query:
    answer_query(user_query, speak_answers)

# --- Last answer (kept across reruns) ---
audio_seconds = 0.0  # length of an answer that starts autoplaying in this run
result = st.session_state.last_result
if result:
    if "error" in result:
        st.error(f"LMS Error: {result['error']}")
    else:
        st.code(result["sql"], language="sql")
        st.success(result["final"])
    notice = st.session_state.pop("tts_notice", None)
    if notice:
        st.warning(notice)
    pcm = st.session_state.last_pcm
    if pcm:
        if not st.session_state.audio_stopped:
            autoplay = st.session_state.autoplay_pending
            st.session_state.autoplay_pending = False
            # each replay adds 1 ms of silence: new bytes give a new media URL, so autoplay fires again
            rate = st.session_state.last_rate
            clip = pcm + b"\x00\x00" * (rate // 1000) * st.session_state.replay_nonce
            st.audio(pcm_to_wav(clip, rate), format="audio/wav", autoplay=autoplay)
            if autoplay:
                audio_seconds = pcm_duration(clip, rate)
        col_replay, col_stop, _ = st.columns([1, 1, 8])
        col_replay.button("🔁 Replay", key="replay_audio", on_click=replay_answer)
        col_stop.button(
            "🔇 Stop",
            key="stop_audio",
            on_click=stop_answer,
            disabled=st.session_state.audio_stopped,
        )
    if "raw" in result:
        with st.expander("Raw Database Result"):
            st.text(result["raw"])

# --- Data Visualization ---
st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    st.subheader("Student Directory")
    st.dataframe(pd.read_csv("data.csv"), width="stretch")
with col2:
    st.subheader("Course Catalog")
    st.dataframe(pd.read_csv("courses.csv"), width="stretch")


# --- Hands-free loop (runs last, so the page is fully drawn first) ---
def hands_free_turn(status, audio_seconds):
    """Wait out the spoken answer, listen for one utterance, then rerun with the result.

    Every status update is a point where Streamlit can interrupt this run (a click, or
    toggling hands-free off), and record_utterance always closes the mic on the way out.
    """
    playback_started = time.monotonic()
    playback_ended = playback_started + audio_seconds
    if audio_seconds:
        wait_until = playback_ended + HANDS_FREE_MARGIN  # mic stays closed while the answer plays
        while (remaining := wait_until - time.monotonic()) > 0:
            status.info(f"🔊 Speaking… listening again in {remaining:.0f}s")
            time.sleep(min(0.2, remaining))

    model = load_whisper_model()
    speech_started = None

    def on_tick(rms, speaking):
        nonlocal speech_started
        if speaking and speech_started is None:
            speech_started = time.monotonic() - 0.25
        status.info("🎙️ Listening… (hearing you)" if speaking else "🎙️ Listening… ask a question")

    while True:
        status.info("🎙️ Listening… ask a question")
        speech_started = None
        audio = record_utterance(max_wait_seconds=HANDS_FREE_MAX_WAIT, on_tick=on_tick)
        if audio is None:
            continue  # nobody spoke: keep listening
        status.info("📝 Transcribing…")
        text = transcribe_audio(model, audio)
        if is_hallucination(text):
            continue
        if audio_seconds and is_echo(
            text,
            st.session_state.last_spoken,
            capture_started_at=speech_started or time.monotonic(),
            playback_started_at=playback_started,
            playback_ended_at=playback_ended,
        ):
            continue
        break

    command = parse_command(text)
    if command is Command.STOP:
        stop_answer()
        st.session_state.flash = "⏹ Stopped"
    elif command is Command.REPEAT:
        if st.session_state.last_pcm:
            replay_answer()
        else:
            st.session_state.flash = "Nothing to repeat"
    elif command is Command.MUTE:
        st.session_state.pending_tts_on = False
        st.session_state.flash = "🔇 Voice off"
    elif command is Command.UNMUTE:
        st.session_state.pending_tts_on = True
        st.session_state.flash = "🔊 Voice on"
    elif command is Command.EXIT:
        st.session_state.pending_hands_free_off = True
        st.session_state.flash = "👋 Hands-free mode off"
    else:
        st.session_state.pending_query = text
    st.rerun()


if st.session_state.hands_free:
    if st.session_state.recording:
        hands_free_status.info("Stop the manual recording (⏹) to use hands-free mode.")
    else:
        hands_free_turn(hands_free_status, audio_seconds)
