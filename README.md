# Voice-Activated LMS (Whisper + MCP)

Live microphone transcription using OpenAI Whisper, connected to a headless LMS backend via MCP (Model Context Protocol), with a Streamlit UI. Common questions are answered by small local models and pre-written SQL templates; Gemini handles the rest. Answers are spoken aloud with [Inworld TTS](https://docs.inworld.ai/tts/synthesize-speech), hands-free.

For how the pieces fit together (processes, threading, the request pipeline, known gaps), see [ARCHITECTURE.md](ARCHITECTURE.md).

## What it does

Speak a question about the LMS (e.g., *"Which instructor is teaching Alice Johnson?"*) and the system:
1. Transcribes your speech in real time using Whisper
2. Converts the question to SQL: a local intent classifier picks one of 12 pre-written SQL templates and fills in names from the database; questions no template covers go to Gemini
3. Runs the query against the LMS database (read-only, in-memory SQLite built from the CSVs)
4. Phrases the result as one sentence: a fixed sentence for template questions, otherwise Gemini (or, optionally, a small local LLM)
5. Speaks the answer aloud (Inworld TTS) and listens for your next question or a voice command

## Project structure

```
voice-agentic-ai/
├── live_mic.py              # Live mic transcription loop (terminal) + reusable MicRecorder class
├── voice_lms_agent.py       # Terminal-based voice agent (mic → Whisper → MCP LMS → speech)
├── tts_inworld.py           # Inworld TTS client, text cleanup, chunking, interruptible Speaker
├── voice_commands.py        # Voice commands + Whisper-hallucination / echo filters
├── tests/                   # unittest suite (no network, no audio hardware)
├── MCP_LMS/
│   └── MCP_Complete_Final/
│       ├── app.py           # Streamlit UI with 🎤 mic button
│       ├── server.py        # MCP server exposing LMS tools; routes between templates, local models and Gemini
│       ├── client.py        # MCP client
│       ├── sql_templates.py # SQL templates, fixed answers, fuzzy name matching / slot filling
│       ├── intent_router.py # k-NN intent classifier over sentence embeddings
│       ├── answer_writer.py # Optional local LLM that phrases non-template answers
│       ├── data.csv         # Student data
│       ├── courses.csv      # Course catalog
│       └── enrollments.csv
├── models/
│   ├── intent_encoder/      # all-MiniLM-L6-v2 weights (~91 MB), used by intent_router.py
│   └── answer_writer/       # Qwen2.5-0.5B-Instruct config + tokenizer, used by answer_writer.py (weights downloaded separately)
├── ARCHITECTURE.md          # Design and request-pipeline details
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

The intent classifier's weights (`models/intent_encoder/`, about 91 MB) come with the repository. The answer writer's weights are too large for GitHub (988 MB), so download them once into `models/answer_writer/` (pinned to the revision the code was tested with):
```bash
curl -L -o models/answer_writer/model.safetensors \
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/model.safetensors
```
This is only needed for the optional **Phrase answers with local model** setting; without the file the server uses Gemini for those answers. Nothing is downloaded from Hugging Face at runtime.

Create a `.env` file inside `MCP_LMS/MCP_Complete_Final/`:
```
GOOGLE_API_KEY=your_key_here
INWORLD_API_KEY=your_inworld_base64_credential
```

The Google key can be obtained from [Google AI Studio](https://aistudio.google.com/). Click **"Create API Key"** and copy the generated key into your `.env` file. It is used for the Gemini fallback (`gemini-3.5-flash-lite`, `MODEL_ID` in `server.py`); questions that match a template are answered without calling Gemini at all.

### Local models (templates and answer phrasing)

The MCP server tries cheap local paths first and calls Gemini only when they cannot handle the question:

- **SQL templates.** `intent_router.py` embeds the question with all-MiniLM-L6-v2 (names masked out, so it compares *what* is asked, not *who* about) and takes a top-3 vote over the example phrasings in `sql_templates.py`. If the best match is a template with similarity ≥ 0.6, and every slot (student, course, instructor) fuzzy-matches exactly one name in the database, the template's SQL is used. Counting, averaging, filtering and comparing questions ("how many…", "average…", "above 3.0") always go to Gemini. Slot values come only from the database, never from the transcript.
- **Fixed answers.** Template questions get a fixed sentence filled with the result values, e.g. *"Alice Johnson has Dr. Smith for Cloud Data Management."*
- **Local answer writer** (opt-in). With the Streamlit sidebar toggle **Phrase answers with local model**, non-template answers are phrased by Qwen2.5-0.5B-Instruct instead of Gemini. The model only sees the question, column names and row count, and writes a sentence with `{Column}` placeholders that code fills in, so it cannot misquote data; sentences that fail the checks fall back to Gemini. It is slow on CPU (roughly 5–17 s per answer).

The server logs each routing decision (`Intent: <template> (<similarity>) slots={...} -> template` or `-> Gemini`) to stderr. If a model fails to load, the server quietly uses Gemini for the rest of the session.

### Spoken answers (Inworld TTS)

1. Sign in at [platform.inworld.ai](https://platform.inworld.ai/), open **Settings → API Keys** and create a **Standard** key (Realtime-only keys cannot call TTS).
2. Copy the **Base64** credential and paste it as `INWORLD_API_KEY` exactly as shown, without a `Basic ` prefix and without encoding it again. (If you paste a raw `key_id:secret` pair instead, it is Base64-encoded for you.)
3. Check it works: `python tts_inworld.py "Alice Johnson is taught by Dr. Smith."` (add `--out answer.wav` to write a file instead of playing it).

Without `INWORLD_API_KEY` everything works as before, text only. `.env` is read from the repo root first, then from `MCP_LMS/MCP_Complete_Final/`; real environment variables always win. The key stays in the Python process and is never sent to the browser.

| Variable | Default | Meaning |
|---|---|---|
| `INWORLD_API_KEY` | *(unset → no speech)* | Base64 credential from the Inworld Portal |
| `INWORLD_TTS_ENABLED` | `1` | Set `0` to turn speech off while keeping the key |
| `INWORLD_TTS_VOICE` | `Ashley` | Voice ID |
| `INWORLD_TTS_MODEL` | `inworld-tts-2` | Model ID; `inworld-tts-2-flash` is faster and cheaper (`inworld-tts-1*` models were discontinued in June 2026) |
| `INWORLD_TTS_SAMPLE_RATE` | `24000` | PCM sample rate requested from Inworld (8000–48000) |
| `INWORLD_TTS_SPEAKING_RATE` | `1.0` | Speech speed, 0.5–1.5 |
| `INWORLD_TTS_NORMALIZATION` | `ON` | Server-side reading of numbers, emails and dates: `ON`, `OFF` or `AUTO` |
| `INWORLD_TTS_OUTPUT_DEVICE` | *(system default)* | Terminal agent only: `sounddevice` output device name or index, e.g. `pulse` |

Inworld bills per character when synthesis starts, so stopping an answer does not refund it; "repeat" and **Replay** reuse the cached audio instead of calling the API again.

## Running

### Streamlit UI (mic button in browser)
```bash
cd MCP_LMS/MCP_Complete_Final
streamlit run app.py
```
Click **🎤** to start recording, **⏹** to stop — your question is transcribed and sent to the LMS automatically. The answer plays in the browser (sidebar toggle **Read answers aloud**), with **🔁 Replay** and **🔇 Stop** buttons under it. Browsers only autoplay after you have clicked something on the page, which the 🎤 click already does.

**Hands-free mode** (sidebar toggle, off by default): the app listens for a question, stops when you pause, runs it, speaks the answer, then listens again. The mic stays closed while the answer plays, so it does not hear itself. Say **"goodbye"** (or flip the toggle) to leave hands-free mode; the other voice commands below also work. The 🎤 button is disabled while hands-free mode is on. The mic is the one on the machine running Streamlit, so run it locally.

### Terminal live transcription only
```bash
python live_mic.py
```

### Terminal voice agent (mic → LMS answer in terminal)
```bash
python voice_lms_agent.py
```
The answer is printed, then spoken. Template SQL is used here too, but the terminal agent always phrases the answer with Gemini (it does not yet use the fixed answers or the local writer). The agent keeps listening, so no keyboard is needed. By default it is half-duplex: mic audio heard while the answer plays, and for `--echo-tail` seconds afterwards, is ignored, and so is anything said while the LMS was thinking.

| Flag | Default | Meaning |
|---|---|---|
| `--no-tts` | off | Text only |
| `--voice NAME` | `INWORLD_TTS_VOICE` / `Ashley` | Inworld voice ID |
| `--tts-model ID` | `INWORLD_TTS_MODEL` / `inworld-tts-2` | Inworld model ID |
| `--speaking-rate X` | `INWORLD_TTS_SPEAKING_RATE` / `1.0` | 0.5–1.5 |
| `--barge-in` | off | Speaking over the answer interrupts it (use headphones) |
| `--barge-threshold RMS` | `max(0.05, 5 × --silence-threshold)` | Loudness that counts as an interruption |
| `--echo-tail SEC` | `0.5` | Mic audio ignored after playback ends |
| `--silence-threshold`, `--silence-seconds`, `--min-phrase-seconds`, `--show-sql`, `--model` | | Unchanged speech-detection and Whisper options |

CLI flags override the environment variables.

### Voice commands

A command only counts when it is the **whole** utterance (at most four words, ignoring "please", "okay", "hey", "um"), so "Stop… which courses is Bob in?" is still a question.

| Say | Effect |
|---|---|
| "stop", "stop talking", "cancel", "never mind", "be quiet", "enough" | Stop the current answer |
| "repeat", "repeat that", "say that again", "come again", "pardon", "what?" | Replay the last answer from cached audio (an answer that was cut off is synthesized again) |
| "mute", "voice off", "text only" | Stop speaking answers (text continues) |
| "unmute", "voice on", "speak answers" | Speak answers again |
| "goodbye", "exit", "quit", "stop listening" | End the terminal session / leave Streamlit hands-free mode |

A lone "bye" is deliberately *not* an exit command: Whisper often hallucinates "Bye." or "Thank you." from background noise, so those phrases are ignored when they are the whole utterance.

**Barge-in and headphones.** Without `--barge-in` you cannot talk over an answer: the mic is closed while it plays, so wait for it to finish (answers are usually one sentence) and say "repeat" if you missed it. In Streamlit, cut an answer short with **🔇 Stop** or the player's pause button. With `--barge-in`, two consecutive loud mic blocks (≥0.5 s), after the first 0.4 s of playback, stop the answer immediately, and what you say is handled as a command or a new question. There is no acoustic echo cancellation here, so on laptop speakers the agent's own voice can trigger barge-in; use headphones, or raise `--barge-threshold`.

## WSL2 audio

WSLg exposes PulseAudio, but PortAudio (used by `sounddevice`) goes through ALSA, which needs the pulse plugin:
```bash
sudo apt install libportaudio2 libasound2-plugins
```
If `python -m sounddevice` does not list a working default device, route ALSA to PulseAudio with `~/.asoundrc`:
```
pcm.!default { type pulse }
ctl.!default { type pulse }
```
or set `INWORLD_TTS_OUTPUT_DEVICE=pulse`. If the output device refuses 24 kHz, the agent asks Inworld for the device's own rate instead (no resampling). Allow microphone access for WSL in Windows privacy settings. WSLg audio adds some latency, so headphones help. The Streamlit app plays answers in the (Windows) browser, so its output does not depend on WSL audio at all.

## Tests

```bash
python -m unittest discover -s tests -v
```
The tests fake HTTP and the sound device, so they need no network, API key or audio hardware. `test_intent_router.py` runs the real encoder from `models/intent_encoder` (skipped if it is missing); `test_answer_writer.py` fakes the LLM.

| File | Covers |
|---|---|
| `test_voice_commands.py` | Command parsing, hallucination and echo filters |
| `test_tts_inworld.py` | TTS config, key handling, text cleanup, chunking, retries, `Speaker` |
| `test_sql_templates.py` | Normalisation, name matching, slot filling, SQL rendering, fixed answers |
| `test_intent_router.py` | Held-out routing accuracy of the intent classifier |
| `test_answer_writer.py` | Placeholder validation and filling for the local answer writer |
