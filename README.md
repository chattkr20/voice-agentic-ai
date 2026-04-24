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
voice-agentic-ai/
├── live_mic.py              # Live mic transcription loop (terminal) + reusable MicRecorder class
├── voice_lms_agent.py       # Terminal-based voice agent (mic → Whisper → MCP LMS)
├── MCP_LMS/
│   └── MCP_Complete_Final/
│       ├── app.py           # Streamlit UI with 🎤 mic button
│       ├── server.py        # MCP server exposing LMS tools
│       ├── client.py        # MCP client
│       ├── data.csv         # Student data
│       ├── courses.csv      # Course catalog
│       └── enrollments.csv
├── benchmarks/              # Model size evaluation scripts and outputs
│   ├── live.py              # Batch transcription of .flac audio files
│   ├── whisper_llm.py       # Single-file transcription test
│   ├── graph.py             # Accuracy vs. runtime plots across model sizes
│   ├── acc_vs_time.png
│   ├── acc_vs_time1.png
│   ├── whisper.pdf          # Whisper reference paper
│   ├── debate_transcripts/  # Multi-speaker benchmark outputs
│   └── single_speaker/      # Single-speaker outputs across model sizes
├── requirements.txt
└── .gitignore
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

The key can be obtained from [Google AI Studio](https://aistudio.google.com/). Click **"Create API Key"** and copy the generated key into your `.env` file.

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
