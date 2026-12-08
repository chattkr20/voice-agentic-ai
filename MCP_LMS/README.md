# 🎓 Headless LMS Dashboard

An AI-powered Learning Management System (LMS) dashboard that allows users to query academic data using natural language. This project leverages the **Model Context Protocol (MCP)** to bridge a Streamlit frontend with a backend server. Common questions are answered locally with pre-written SQL templates picked by a small intent classifier; **Google Gemini** handles everything else.

## 🌟 Features
- **Natural Language Querying**: Ask questions like "Who is teaching Alice Johnson?" and get direct answers.
- **Local SQL Templates**: 12 pre-written queries (a student's GPA, courses or instructors, a course's roster, etc.). A local sentence-embedding classifier picks the template and fills in names fuzzily matched against the database, so no LLM call is needed.
- **Gemini Fallback**: Questions no template covers (counting, averaging, comparing, anything unusual) are translated to SQL by Gemini.
- **Fixed or Local Answers**: Template questions get a fixed spoken sentence. Other answers are worded by Gemini, or optionally by a small local LLM (Qwen2.5-0.5B) that never sees the data values.
- **In-Memory SQL Execution**: Processes queries safely in an isolated, read-only SQLite environment using Pandas.
- **Headless Architecture**: Decouples data logic (Server) from the presentation layer (Client/Dashboard).
- **Voice In, Voice Out**: Ask with the 🎤 button (Whisper) and hear the answer read aloud with Inworld TTS; an optional **Hands-free mode** listens, answers and listens again.

## 🏗️ Architecture
The system follows a Client-Server model over MCP:
1.  **Frontend (Streamlit)**: Captures user input and displays results.
2.  **MCP Client**: Manages the connection and tool calls to the server.
3.  **MCP Server**: 
    -   **SQL Tool** (`get_sql_from_prompt`): Uses a matching template (`intent_router.py` + `sql_templates.py`), otherwise asks Gemini for SQL based on the database schema.
    -   **Execution Tool** (`run_sql_on_csv`): Loads CSVs into a read-only SQLite database and runs the query.
    -   **AI Response Tool** (`ai_response`): Turns the rows into one sentence: the template's fixed answer, the local answer writer (`answer_writer.py`, opt-in), or Gemini.

See the root [`ARCHITECTURE.md`](../ARCHITECTURE.md) for the full request pipeline.

## 📋 Prerequisites
- Python 3.10+
- A Google Gemini API Key (the fallback uses `gemini-3.5-flash-lite`, set by `MODEL_ID` in `server.py`)
- The local models in the repository's `models/` folder. `intent_encoder/` comes with the repository. The answer writer's weights (988 MB, only needed for local answer phrasing) must be downloaded once into `models/answer_writer/`; see the root `README.md`. Without them the server falls back to Gemini.

## ⚙️ Setup & Installation
1. **Install Dependencies**:
   ```bash
   conda create --name "MCP-LMS" python=3.10
   conda activate MCP-LMS
   cd MCP_Complete_Final
   pip install -r requirements.txt
   ```
2. **Environment Configuration**:
   Create a `.env` file and add your Google API key:
   ```
   GOOGLE_API_KEY=your_actual_api_key_here
   ```
   The key can be obtained from the [Google AI Studio](https://aistudio.google.com/api-keys).
   Click "Create API Key" and copy the generated key into your `.env` file.
3. **Spoken answers (optional)**:
   Add the Base64 credential of a Standard Inworld API key (platform.inworld.ai → Settings → API Keys) to the same `.env`:
   ```
   INWORLD_API_KEY=your_inworld_base64_credential
   ```
   Without it the dashboard works as before, text only. The voice features use `live_mic.py`, `tts_inworld.py` and `voice_commands.py` from the repository root, so keep the whole repository checked out. See the root `README.md` for the optional `INWORLD_TTS_*` settings, the voice commands and WSL2 audio setup.

## 🚀 How to Run
Launch the Streamlit dashboard:
```bash
streamlit run app.py
```
The sidebar toggle **Phrase answers with local model** words non-template answers with Qwen2.5-0.5B on your computer instead of Gemini. It is slow on CPU (roughly 5–17 s per answer) and falls back to Gemini when the model's sentence fails its checks. The server logs each routing decision (template or Gemini) to stderr.