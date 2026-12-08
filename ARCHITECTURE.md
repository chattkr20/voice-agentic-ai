# Architecture

This document describes how the voice-activated LMS is put together: the processes, the modules, how a spoken question becomes a spoken answer, and where the local models replace Gemini. For setup, configuration and usage, see [README.md](README.md).


## Overview

```
                ┌───────────────────────────── front end (one of) ─────────────────────────────┐
                │  Streamlit app  MCP_LMS/MCP_Complete_Final/app.py   (browser playback)       │
                │  Terminal agent voice_lms_agent.py                  (sounddevice playback)   │
                └──────────────────────────────────────────────────────────────────────────────┘
   mic ──► live_mic.py ──► Whisper (local) ──► voice_commands.py ──► question text
            (RMS VAD)        "small"            command? hallucination? echo?
                                                                  │
                                                     MCP over stdio (client.py)
                                                                  ▼
                ┌──────────────── MCP server  MCP_LMS/MCP_Complete_Final/server.py ─────────────┐
                │ 1. get_sql_from_prompt ──► intent_router.py + sql_templates.py ──► template SQL│
                │                         └─► (fallback) Gemini ─────────────────► free-form SQL │
                │ 2. run_sql_on_csv     ──► in-memory SQLite (CSVs, read-only) ──► rows as text  │
                │ 3. ai_response        ──► fixed template sentence                              │
                │                         └─► (opt-in) answer_writer.py, local Qwen2.5-0.5B      │
                │                         └─► (fallback) Gemini                                  │
                └───────────────────────────────────────────────────────────────────────────────┘
                                                                  │ answer sentence
                                                                  ▼
                              tts_inworld.py ──► Inworld TTS REST API ──► speaker / <audio>
```

The system has three layers:

1. **Front end.** This layer handles voice capture, transcription, voice commands, display and playback. There are two independent front ends, and both use the same shared root modules.
2. **MCP boundary.** The front end starts `server.py` as a child process and talks to it over stdio with the [Model Context Protocol](https://modelcontextprotocol.io/). All data access and language-model work for answering questions happens on the server side.
3. **LMS server.** It turns a question into SQL, runs it against the CSV tables, and phrases the result as one sentence. It tries cheap local paths first and calls Gemini only when they cannot handle the question.

## Repository layout

| Path | Role |
|---|---|
| `live_mic.py` | Mic capture: `MicRecorder` (start/stop, used by the 🎤 button), `record_utterance()` (VAD capture of one phrase, used by hands-free mode), `transcribe_audio()`, and a standalone rolling-window transcription loop |
| `voice_commands.py` | Pure functions with no audio code: `parse_command()`, `is_hallucination()`, `is_echo()` |
| `tts_inworld.py` | Inworld TTS: `TTSConfig` (env + overrides), `InworldTTS` REST client (`/voice` and `/voice:stream`), text cleanup (`speakable_text`), UTF-16-aware chunking, and `Speaker` (interruptible background playback for the terminal) |
| `voice_lms_agent.py` | Terminal front end: `VoiceLMSAgent` keeps the mic open, applies half-duplex gating and barge-in, and calls the MCP tools |
| `MCP_LMS/MCP_Complete_Final/app.py` | Streamlit front end: text box, 🎤 button, hands-free loop, browser audio playback, settings sidebar, and table views |
| `MCP_LMS/MCP_Complete_Final/client.py` | `MCPClient`: a thin wrapper around `mcp.ClientSession` over `stdio_client`. Running it directly does a one-shot demo query |
| `MCP_LMS/MCP_Complete_Final/server.py` | `FastMCP("student-server")`: tool definitions, the shared SQLite database, and the routing between templates, local models and Gemini |
| `MCP_LMS/MCP_Complete_Final/sql_templates.py` | Template catalogue (SQL, example phrasings, fixed answers), text normalisation, entity vocabulary, fuzzy slot filling, rendering, and answer filling |
| `MCP_LMS/MCP_Complete_Final/intent_router.py` | `IntentClassifier`: k-NN over sentence embeddings (all-MiniLM-L6-v2) |
| `MCP_LMS/MCP_Complete_Final/answer_writer.py` | `AnswerWriter`: the local LLM writes a sentence with `{Column}` placeholders, code checks it, then fills in the values |
| `MCP_LMS/MCP_Complete_Final/*.csv` | The LMS data: `data.csv` (the `students` table), `courses.csv`, `enrollments.csv` |
| `models/intent_encoder/` | all-MiniLM-L6-v2 weights and tokenizer (about 91 MB) |
| `models/answer_writer/` | Qwen2.5-0.5B-Instruct config and tokenizer. The weights (`model.safetensors`, about 988 MB) are git-ignored and downloaded separately (see README) |
| `tests/` | `unittest` suite (see [Testing](#testing)) |
| `benchmarks/` | Offline Whisper model-size evaluation (accuracy vs. runtime). Not used at runtime |

## Process and threading model

**Processes.** Each front end starts one MCP server child process (`python server.py`) with `StdioServerParameters`. Stdout carries the MCP protocol. The server therefore writes every diagnostic (intent decisions, fallbacks, model timings) to **stderr**. On startup the server `chdir`s to its own directory, so relative CSV paths and `.env` resolve no matter where it was started from.

**Streamlit (`app.py`).**
- Streamlit reruns the whole script on every interaction, but an MCP session has to stay open. `LMSConnection` therefore keeps the `MCPClient` on its own asyncio event loop in a daemon thread, and calls `call_tool()` through `run_coroutine_threadsafe`. The session is entered and exited by the same task (`_hold_session`), as `stdio_client`'s cancel scopes require. If a call fails, the server process is restarted and the call is retried once.
- `@st.cache_resource` holds one Whisper model, one `InworldTTS` client and one `LMSConnection` per server process. All browser sessions share them. `@st.cache_data` caches synthesized PCM, keyed by text plus every voice setting, so replays and reruns are never billed again.
- Widgets can only be written before they are drawn. Voice input and voice commands therefore leave `pending_*` keys in `st.session_state`, and the next run applies them at the top of the script.
- Hands-free mode runs at the very end of the script, after the page is drawn, and blocks inside `record_utterance()`. Every status-placeholder update is a point where Streamlit can interrupt the run, and the input stream is always closed on the way out.

**Terminal agent (`voice_lms_agent.py`).**
- A single `sounddevice.InputStream` stays open for the whole session. Its callback puts `(capture_time, block)` tuples on a queue, and the asyncio main loop reads them with `asyncio.to_thread`.
- `Speaker` plays each answer on its own daemon thread. It streams PCM from Inworld and writes it to a `RawOutputStream` in 50 ms slices, so `stop()` takes effect quickly. On cancel it aborts the HTTP response and the output stream.

## Request pipeline

A question passes through three MCP tool calls, made in this order by both front ends:

```
get_sql_from_prompt(p) ──► run_sql_on_csv(query) ──► ai_response(question, result, sql, answer_model)
```

### 1. Question → SQL (`get_sql_from_prompt`)

`template_sql()` tries a pre-written template first. Any failed step falls through to Gemini:

```
question
  │
  ├─ classifier failed to load?                       ──► Gemini
  ├─ asks_for_aggregate()? (how many / average /
  │   compare / most / a number ...)                  ──► Gemini
  ├─ mask_entities(): "Who teaches Alice Johnson?" → "who teaches student"
  ├─ IntentClassifier.classify(): top-3 k-NN vote over embedded template examples
  │     label == "other" or similarity < 0.6          ──► Gemini
  ├─ fill_slots(): every slot must match exactly one DB value
  │     0 or ≥2 matches                               ──► Gemini
  └─ render() ──► "-- template: student_instructors {"student": "Alice Johnson"}\nSELECT ..."
```

The main pieces are:

- **Templates** (`sql_templates.TEMPLATES`): 12 intents, such as `student_gpa`, `student_courses`, `course_instructor`, `top_gpa` and `list_courses`. Each intent has parameterised SQL (`:student`, `:course`, `:instructor`), example phrasings with slot words (`{student}`), and slot names. `NO_TEMPLATE_EXAMPLES` provides an explicit `"other"` class, so that nearby questions the templates cannot answer are not forced into a template.
- **Vocabulary** (`build_vocabulary`): read from the live tables on each call. Students are matched by full name or by any single name part. Courses are matched by normalised ID (`"CS 498"` → `cs498`) or by name. Instructors are matched without titles (`"Dr. Smith"` → `smith`).
- **Fuzzy matching** (`find_matches`): a rapidfuzz ratio of at least 85 over word windows of the same length absorbs Whisper misspellings. Aliases of 4 characters or fewer must match exactly. A name right after a title (`Dr. Smith`) is not counted as a student.
- **Masking.** Queries are masked in the same way as the examples. The classifier therefore compares *what is asked* rather than *who it is about*, and the examples never need to contain real names.
- **Safety.** Slot values always come from the database and are quoted by `quote()`. The rendered SQL never contains free text from the transcript.
- **Template marker.** The leading `-- template: <id> <json>` comment is valid SQL. It travels with the query, so `ai_response` can phrase the answer without classifying the question again.

The **Gemini fallback** sends a fixed three-table schema and the question to `gemini-3.5-flash-lite` (`MODEL_ID` in `server.py`) and returns the raw text. The front ends strip any ```` ```sql ```` fences.

### 2. SQL → rows (`run_sql_on_csv`)

`get_db()` holds one in-memory SQLite connection that is shared by all tools. The three CSVs are loaded into the `students`, `courses` and `enrollments` tables. The database is rebuilt only when a CSV's mtime changes. `PRAGMA query_only = ON` makes it read-only, so SQL generated by Gemini cannot change the shared tables. The result is returned as text: a header row and comma-joined rows, `"No results found."`, or `"Error: ..."`.

### 3. Rows → sentence (`ai_response`)

`answer_without_gemini()` runs the SQL again through `query_rows()`, which returns typed values instead of the text rendering, and then tries these options in order:

1. **Fixed template answer.** If the SQL has a template marker, `fixed_answer()` fills the template's `Answer` (`one` / `many` / `none` / per-`row` phrases) from the result. Several values become `"A, B and C"`, floats are rounded for speech, and paired columns stay together through `{rows}`. Any NULL in the result skips this step.
2. **Local answer writer** (only when `answer_model="local"`, which the Streamlit toggle **Phrase answers with local model** sets). `AnswerWriter` sends Qwen2.5-0.5B the question, the column names and the **row count only**, never the values. The model writes a sentence with `{Column}` placeholders. `check_template()` rejects the sentence if:
   - a placeholder is not a column,
   - the sentence has stray braces or more than 40 words, or
   - it writes out a number or a known DB name that is not in the question.

   Accepted sentences are cached by (masked question, columns, singular/plural), unless they contain literals from the question. Code then fills in the real values, so the model cannot misquote data. When several columns vary across more than 5 rows, the writer gives up.
3. **Gemini.** Gemini receives the question and the text result, and is asked for one complete sentence.

The local models are loaded lazily and only once (`load_router`, `load_writer`). The router is loaded eagerly at server start. If loading fails, the server stores `False` and quietly uses Gemini for the rest of the process. Both models load with `HF_HUB_OFFLINE=1` and `local_files_only=True`, so they never reach the Hugging Face Hub.

## Voice input

| | Streamlit 🎤 | Streamlit hands-free | Terminal agent |
|---|---|---|---|
| Capture | `MicRecorder` start/stop | `record_utterance()` | Continuous `InputStream` |
| End of speech | User clicks ⏹ | 1 s below RMS 0.01 | `--silence-seconds` below `--silence-threshold` |
| Whisper | `small`, beam 4, `fp16=False`, English | same | `--model` (default `small`), and also `condition_on_previous_text=False` |

The mic is the one on the machine running the Python process, which is not necessarily the browser's machine. Each transcript passes through filters from `voice_commands.py` before it becomes a question:

1. `is_hallucination`: drops empty transcripts and Whisper's usual noise phrases ("Thank you.", "Bye.", "you", and so on).
2. `is_echo`: drops a transcript that is at least 70% similar to the last spoken answer, but only for captures that started during playback or up to 2 s after it. There is deliberately no substring rule, so a short follow-up question is never dropped.
3. `parse_command`: a whole utterance of at most 4 words, ignoring filler words, that matches a STOP / REPEAT / MUTE / UNMUTE / EXIT phrase. Anything else is a question.

## Voice output

`tts_inworld.py` is shared by both front ends but used differently:

- **Text preparation.** `speakable_text()` replaces error answers (`"Error: ..."`) and empty answers with `FALLBACK_SPEECH`. It also strips markdown, URLs, emoji, `[...]` (which TTS-2 reads as steering tags) and `<...>` (which it reads as SSML). `chunk_text()` splits the text at sentence boundaries into pieces of at most 1,500 UTF-16 units, below the API limits.
- **Streamlit.** It calls `synthesize_pcm()`, the non-streaming `/voice` endpoint, wraps the PCM in a WAV, and plays it with `st.audio(autoplay=True)` in the browser. Replay appends 1 ms of silence per replay, so the bytes change and autoplay fires again. The audio length is passed to hands-free mode, which keeps the mic closed until playback has finished plus a 0.8 s margin.
- **Terminal.** `Speaker` streams PCM from `/voice:stream` (NDJSON) to `sounddevice`. It first checks that the device accepts 24 kHz and otherwise asks Inworld for the device's own rate, so no resampling is needed. It keeps the complete PCM for "repeat". Mic gating is half-duplex: audio captured while speaking, and for `--echo-tail` seconds afterwards, is ignored, and audio queued while the LMS was thinking is discarded. With `--barge-in`, two loud blocks in a row after the first 0.4 s of playback stop the answer, and those blocks become the start of the next phrase.
- **Failure policy.** One retry with jittered backoff for 429, 5xx and connection errors, and only before any audio has been delivered. A 401, 402 or 403 (`TTSAuthError`) turns voice off for the session. PortAudio errors turn local playback off but keep the agent running. Without `INWORLD_API_KEY`, everything still works as text only.

## Configuration and secrets

- `.env` is loaded from the repo root and then from `MCP_LMS/MCP_Complete_Final/`. Real environment variables take precedence.
  - `GOOGLE_API_KEY` is read by the MCP server.
  - `INWORLD_API_KEY` and the optional `INWORLD_TTS_*` variables are read by the front end process.
- The Inworld key stays inside the Python process and is never sent to the browser.
- CLI flags of the terminal agent override the `INWORLD_TTS_*` variables (`TTSConfig.from_env(**overrides)`).
- There are two dependency files. The root `requirements.txt` covers the whole repository. `MCP_LMS/MCP_Complete_Final/requirements.txt` adds pinned versions for the LMS app.

## Testing

Run `python -m unittest discover -s tests -v`. The tests fake HTTP and the sound device, so they need no network, API keys or audio hardware.

| File | Covers |
|---|---|
| `test_voice_commands.py` | Command parsing, hallucination and echo filters |
| `test_tts_inworld.py` | Config, key normalisation, text cleanup, chunking, retry and auth policy, `Speaker` |
| `test_sql_templates.py` | Normalisation, vocabulary, slot filling, rendering and marker parsing, fixed answers |
| `test_answer_writer.py` | Placeholder validation and filling. The model itself is faked |
| `test_intent_router.py` | Held-out routing accuracy with the **real** encoder. Skipped if `models/intent_encoder` is missing |

## Known gaps and loose ends

- **The terminal agent skips the template answers.** `voice_lms_agent.ask_lms()` calls `ai_response` without `sql` or `answer_model`. Its template-routed questions still get template SQL, but the wording always comes from Gemini, never from the fixed answers or the local writer. The Streamlit app passes both.
- **Gemini SQL is not validated** before it runs. Read-only mode prevents writes, but a bad query comes back as `"Error: ..."` text, which is then sent to Gemini or spoken as the fallback apology.
- **Unused tools.** `get_student_gpa` and `analyze_student_progress` are still exposed by the server, but no front end calls them. `server.py` and `client.py` also keep the previous versions as commented-out code at the top of the file.
- **Local TTS was never wired in.** `models/local_tts/codec/model_config.json` (xcodec2) and `third_party/inworld-tts` are prepared but nothing imports them. `third_party/inworld-tts` is committed as a submodule gitlink with no `.gitmodules` entry, so `git submodule` commands fail on it. The untracked `local_tts/` directory contains only `__pycache__`.
- **Answer-writer weights are not in git.** `models/answer_writer/model.safetensors` (988 MB) exceeds GitHub's 100 MB file limit, so it is git-ignored and downloaded from Hugging Face (see README). The intent encoder's weights (about 91 MB) are committed as an ordinary git object, not with Git LFS.
