import sys
from pathlib import Path

# make live_mic importable from the URSA root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import asyncio

import pandas as pd
import streamlit as st
import whisper

from client import MCPClient
from live_mic import MicRecorder, MODEL_NAME, transcribe_audio

st.set_page_config(page_title="Personal AI-LMS", layout="wide")
st.title("🎓 Headless LMS Dashboard")


@st.cache_resource
def load_whisper_model():
    return whisper.load_model(MODEL_NAME)


async def run_lms_interaction(user_query):
    client = MCPClient()
    try:
        await client.connect_to_server("server.py")
        sql_resp = await client.call_tool("get_sql_from_prompt", {"p": user_query})
        query = sql_resp[0].text.strip().replace("```sql", "").replace("```", "").strip()
        db_resp = await client.call_tool("run_sql_on_csv", {"query": query})
        raw_data = db_resp[0].text
        ai_resp = await client.call_tool("ai_response", {"question": user_query, "result": raw_data})
        final_answer = ai_resp[0].text if isinstance(ai_resp, list) else ai_resp
        return query, raw_data, final_answer
    finally:
        await client.exit_stack.aclose()


# session state defaults
if "recording" not in st.session_state:
    st.session_state.recording = False
if "recorder" not in st.session_state:
    st.session_state.recorder = None
if "lms_query" not in st.session_state:
    st.session_state.lms_query = ""

# --- Main UI ---
col_input, col_mic = st.columns([9, 1])

with col_mic:
    st.write("")  # vertical alignment nudge
    if not st.session_state.recording:
        if st.button("🎤", help="Click to start recording"):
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
                st.session_state.lms_query = transcribe_audio(model, audio)
            st.rerun()

with col_input:
    user_query = st.text_input(
        "Ask your LMS",
        key="lms_query",
        placeholder="e.g., Which instructor is teaching Alice Johnson? (or use 🎤)",
    )

if st.button("Run Query") and user_query:
    with st.spinner("Connecting to LMS Server..."):
        try:
            sql, raw, final = asyncio.run(run_lms_interaction(user_query))
            st.code(sql, language="sql")
            st.success(final)
            with st.expander("Raw Database Result"):
                st.text(raw)
        except Exception as e:
            st.error(f"LMS Error: {e}")

# --- Data Visualization ---
st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    st.subheader("Student Directory")
    st.dataframe(pd.read_csv("data.csv"), width="stretch")
with col2:
    st.subheader("Course Catalog")
    st.dataframe(pd.read_csv("courses.csv"), width="stretch")
