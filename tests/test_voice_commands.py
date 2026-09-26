"""Unit tests for voice_commands (pure functions)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice_commands import (  # noqa: E402
    Command,
    is_echo,
    is_hallucination,
    normalize_text,
    parse_command,
    similarity,
)

ANSWER = "Alice Johnson is taught by Dr. Smith in CS498, Introduction to Machine Learning."


class NormalizeTests(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_text("  Stop!  "), "stop")
        self.assertEqual(normalize_text("That’s enough."), "that's enough")
        self.assertEqual(normalize_text("'Quoted' words"), "quoted words")
        self.assertEqual(normalize_text("Good-bye..."), "good bye")


class ParseCommandTests(unittest.TestCase):
    def test_commands(self):
        cases = {
            "Stop.": Command.STOP,
            "stop talking": Command.STOP,
            "Okay, stop!": Command.STOP,
            "Stop, stop.": Command.STOP,
            "Never mind.": Command.STOP,
            "That's enough.": Command.STOP,
            "Repeat.": Command.REPEAT,
            "Say that again, please.": Command.REPEAT,
            "Please say that again": Command.REPEAT,
            "Come again?": Command.REPEAT,
            "What?": Command.REPEAT,
            "Mute.": Command.MUTE,
            "Voice off.": Command.MUTE,
            "Unmute": Command.UNMUTE,
            "Hey, voice on.": Command.UNMUTE,
            "Goodbye.": Command.EXIT,
            "Good-bye!": Command.EXIT,
            "Exit": Command.EXIT,
            "Quit.": Command.EXIT,
            "Stop listening.": Command.EXIT,
        }
        for text, command in cases.items():
            with self.subTest(text=text):
                self.assertIs(parse_command(text), command)

    def test_questions_are_not_commands(self):
        for text in (
            "Which students stopped attending?",
            "Stop. Which courses is Bob in?",
            "Repeat the list of courses for Alice.",
            "What is Alice's GPA?",
            "Who teaches the quit smoking course?",
            "",
            "...",
        ):
            with self.subTest(text=text):
                self.assertIsNone(parse_command(text))

    def test_bare_bye_does_not_exit(self):
        for text in ("Bye.", "Bye bye.", "bye"):
            with self.subTest(text=text):
                self.assertIsNone(parse_command(text))

    def test_word_limit_after_filler_removal(self):
        self.assertIs(parse_command("um okay please say that again"), Command.REPEAT)
        self.assertIsNone(parse_command("could you please say that again"))


class HallucinationTests(unittest.TestCase):
    def test_hallucinations(self):
        for text in ("", "  ", "...", "Thank you.", "Thanks for watching!", "you", "Bye.", "Okay."):
            with self.subTest(text=text):
                self.assertTrue(is_hallucination(text))

    def test_real_utterances(self):
        for text in ("Thank you, what is Bob's GPA?", "Stop.", "Who teaches CS498?", "Alice Johnson?"):
            with self.subTest(text=text):
                self.assertFalse(is_hallucination(text))


class EchoTests(unittest.TestCase):
    def test_similarity(self):
        self.assertAlmostEqual(similarity(ANSWER, ANSWER.upper()), 1.0)
        self.assertLess(similarity("Alice Johnson?", ANSWER), 0.7)

    def test_echo_during_playback(self):
        heard = "Alice Johnson is taught by doctor Smith in CS498 introduction to machine learning"
        self.assertTrue(is_echo(heard, ANSWER, 105.0, 100.0, None))

    def test_echo_shortly_after_playback(self):
        self.assertTrue(is_echo(ANSWER, ANSWER, 111.5, 100.0, 110.0))
        self.assertTrue(is_echo(ANSWER, ANSWER, 112.0, 100.0, 110.0))

    def test_outside_window_is_never_echo(self):
        self.assertFalse(is_echo(ANSWER, ANSWER, 112.5, 100.0, 110.0))
        self.assertFalse(is_echo(ANSWER, ANSWER, 99.0, 100.0, 110.0))  # began before playback

    def test_short_follow_up_passes(self):
        self.assertFalse(is_echo("Alice Johnson?", ANSWER, 110.5, 100.0, 110.0))
        self.assertFalse(is_echo("Who teaches Alice Johnson?", ANSWER, 105.0, 100.0, None))

    def test_nothing_spoken_yet(self):
        self.assertFalse(is_echo(ANSWER, "", 105.0, 100.0, None))
        self.assertFalse(is_echo(ANSWER, ANSWER, 105.0, 0.0, 0.0))

    def test_threshold(self):
        self.assertFalse(is_echo(ANSWER, ANSWER, 105.0, 100.0, None, threshold=1.01))


if __name__ == "__main__":
    unittest.main()
