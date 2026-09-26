"""Hands-free voice commands and transcript filters (pure functions, no audio dependencies)."""
from __future__ import annotations

import difflib
import re
from enum import Enum

MAX_COMMAND_WORDS = 4
ECHO_WINDOW_SECONDS = 2.0   # echo filter only looks at captures that began this soon after playback
ECHO_SIMILARITY = 0.7


class Command(Enum):
    STOP = "stop"
    REPEAT = "repeat"
    MUTE = "mute"
    UNMUTE = "unmute"
    EXIT = "exit"


# Whole-utterance matches only, so "stop ... which courses is Bob in" stays a question.
# Bare "bye" is deliberately absent: Whisper hallucinates "Bye." from background noise.
_PHRASES: dict[Command, set[str]] = {
    Command.STOP: {
        "stop", "stop it", "stop talking", "cancel", "never mind", "nevermind",
        "be quiet", "quiet", "shut up", "enough", "that's enough", "pause",
    },
    Command.REPEAT: {
        "repeat", "repeat that", "say that again", "again", "come again",
        "pardon", "what", "one more time", "replay",
    },
    Command.MUTE: {"mute", "voice off", "text only"},
    Command.UNMUTE: {"unmute", "voice on", "speak answers"},
    Command.EXIT: {"goodbye", "good bye", "exit", "quit", "stop listening"},
}
_FILLER = {"please", "ok", "okay", "hey", "um", "uh"}

# What Whisper tends to "hear" in silence, noise or a speaker's echo tail.
_HALLUCINATIONS = {
    "you", "thank you", "thank you very much", "thank you so much", "thanks",
    "thanks for watching", "thank you for watching", "thank you so much for watching",
    "please subscribe", "like and subscribe", "subtitles by the amara org community",
    "bye", "bye bye", "so", "okay", "ok", "hmm", "um", "uh",
}


def normalize_text(text: str) -> str:
    """Lowercase, drop punctuation (keeping in-word apostrophes) and collapse spaces."""
    text = text.lower().replace("’", "'").replace("‘", "'")
    text = re.sub(r"[^a-z0-9']+", " ", text)
    text = re.sub(r"(?<![a-z])'|'(?![a-z])", " ", text)
    return " ".join(text.split())


def parse_command(transcript: str) -> Command | None:
    """Return the command if the whole utterance (at most 4 words, minus filler) is one."""
    words = [w for w in normalize_text(transcript).split() if w not in _FILLER]
    words = [w for i, w in enumerate(words) if i == 0 or w != words[i - 1]]  # "stop, stop"
    if not words or len(words) > MAX_COMMAND_WORDS:
        return None
    phrase = " ".join(words)
    for command, phrases in _PHRASES.items():
        if phrase in phrases:
            return command
    return None


def is_hallucination(transcript: str) -> bool:
    """True for empty/punctuation-only transcripts and Whisper's usual noise phrases."""
    normalized = normalize_text(transcript)
    return not normalized or normalized in _HALLUCINATIONS


def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, normalize_text(a), normalize_text(b)).ratio()


def is_echo(
    transcript: str,
    last_spoken: str,
    capture_started_at: float,
    playback_started_at: float,
    playback_ended_at: float | None,
    window: float = ECHO_WINDOW_SECONDS,
    threshold: float = ECHO_SIMILARITY,
) -> bool:
    """True if the transcript is probably the assistant hearing its own answer.

    Only captures that began during playback, or at most `window` seconds after it ended
    (`playback_ended_at` is None while still playing), are considered; outside that window
    nothing is ever treated as echo. There is deliberately no substring rule, so a short
    follow-up like "Alice Johnson?" is never dropped for appearing in the last answer.
    """
    if not last_spoken or not playback_started_at or capture_started_at < playback_started_at:
        return False
    if playback_ended_at is not None and capture_started_at > playback_ended_at + window:
        return False
    return similarity(transcript, last_spoken) >= threshold
