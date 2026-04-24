# Voice-Activated LMS (Whisper + MCP)

Live microphone transcription using OpenAI Whisper, connected to a headless LMS backend via MCP (Model Context Protocol), with a Streamlit UI.

## What it does

Speak a question about the LMS (e.g., *"Which instructor is teaching Alice Johnson?"*) and the system:
1. Transcribes your speech in real time using Whisper
2. Converts the question to SQL via an LLM
3. Runs the query against the LMS database
4. Returns a natural language answer in the UI

## Project structure

```
voice-lms/
├── live_mic.py          # Live mic transcription loop (terminal) + reusable MicRecorder class
├── live.py              # Batch transcription of .flac audio files
├── voice_lms_agent.py   # Terminal-based voice agent (mic → Whisper → MCP LMS)
├── whisper_llm.py       # Simple single-file transcription script
├── graph.py             # Accuracy vs. time plots across Whisper model sizes
├── MCP_LMS/
│   └── MCP_Complete_Final/
│       ├── app.py       # Streamlit UI with 🎤 mic button
│       ├── server.py    # MCP server exposing LMS tools
│       ├── client.py    # MCP client
│       ├── data.csv     # Student data
│       ├── courses.csv  # Course catalog
│       └── enrollments.csv
└── Single_speaker/      # Whisper transcription outputs across model sizes
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file inside `MCP_LMS/MCP_Complete_Final/`:
```
GOOGLE_API_KEY=your_key_here
```

## Running

### Streamlit UI (mic button in browser)
```bash
cd MCP_LMS/MCP_Complete_Final
streamlit run app.py
```
Click **🎤** to start recording, **⏹** to stop — your question is transcribed and sent to the LMS automatically.

### Terminal live transcription only
```bash
python live_mic.py
```

### Terminal voice agent (mic → LMS answer in terminal)
```bash
python voice_lms_agent.py
```
