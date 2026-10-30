"""Tests for answer_writer: sentence checks without the model, plus one opt-in run of the real model.

The model run takes ~15 s on CPU, so it only runs with RUN_LOCAL_MODEL_TESTS=1.
"""
import os
import sqlite3
import sys
import unittest
from pathlib import Path

import pandas as pd

LMS = Path(__file__).resolve().parent.parent / "MCP_LMS" / "MCP_Complete_Final"
sys.path.insert(0, str(LMS))

from answer_writer import DEFAULT_MODEL, EMPTY_ANSWER, AnswerWriter, check_template, varying_columns  # noqa: E402

COLUMNS = ["Name", "GPA"]
KNOWN = {"Alice Johnson", "alice", "Ben Smith", "ben"}


class CheckTemplateTest(unittest.TestCase):
    def test_placeholders_are_mapped_to_real_column_names(self):
        self.assertEqual(check_template("{name}'s GPA is {gpa}.", COLUMNS, "What is Ben's GPA?", KNOWN),
                         ("{Name}'s GPA is {GPA}.", True))

    def test_unknown_column_or_no_placeholder_is_rejected(self):
        self.assertIsNone(check_template("{Student} has {GPA}.", COLUMNS, "q", KNOWN))
        self.assertIsNone(check_template("All the students are listed.", COLUMNS, "q", KNOWN))

    def test_invented_numbers_and_names_are_rejected(self):
        self.assertIsNone(check_template("{Name} has a GPA of 3.9.", COLUMNS, "What is Ben's GPA?", KNOWN))
        self.assertIsNone(check_template("Alice Johnson's GPA is {GPA}.", COLUMNS, "What is Ben's GPA?", KNOWN))

    def test_literals_from_the_question_are_allowed_but_not_cached(self):
        self.assertEqual(check_template("{Name} has a GPA above 3.5.", COLUMNS, "Who has a GPA above 3.5?", KNOWN),
                         ("{Name} has a GPA above 3.5.", False))
        self.assertEqual(check_template("Ben Smith's GPA is {GPA}.", COLUMNS, "What is Ben Smith's GPA?", KNOWN),
                         ("Ben Smith's GPA is {GPA}.", False))

    def test_varying_columns(self):
        rows = [("Ann", "Logic"), ("Bo", "Logic")]
        self.assertEqual(varying_columns("{Name} takes {Course}.", ["Name", "Course"], rows), ["Name"])


class WithoutModelTest(unittest.TestCase):
    def setUp(self):
        self.writer = AnswerWriter.__new__(AnswerWriter)   # skip loading weights
        self.writer.cache = {}

    def test_empty_result_and_missing_values_skip_the_model(self):
        self.assertEqual(self.writer.answer("q", COLUMNS, [], "k"), EMPTY_ANSWER)
        self.assertIsNone(self.writer.answer("q", COLUMNS, [("Ann", None)], "k"))

    def test_cached_sentence_is_reused_without_generating(self):
        self.writer.cache[("k", ("Name", "GPA"), True)] = "{Name}'s GPA is {GPA}."
        self.writer.generate = lambda *args: self.fail("should not generate")
        self.assertEqual(self.writer.answer("q", COLUMNS, [("Ann", 3.25)], "k"), "Ann's GPA is 3.25.")


@unittest.skipUnless(os.environ.get("RUN_LOCAL_MODEL_TESTS") == "1" and (DEFAULT_MODEL / "model.safetensors").exists(),
                     "set RUN_LOCAL_MODEL_TESTS=1 to run the local model (~15 s)")
class LocalModelTest(unittest.TestCase):
    def test_average_gpa_sentence_uses_the_real_value(self):
        conn = sqlite3.connect(":memory:")
        pd.read_csv(LMS / "data.csv").to_sql("students", conn, index=False)
        cursor = conn.execute("SELECT AVG(GPA) FROM students")
        answer = AnswerWriter().answer("What is the average GPA of all students?",
                                       [d[0] for d in cursor.description], cursor.fetchall(), "avg", KNOWN)
        self.assertIsNotNone(answer)
        self.assertIn("3.58", answer)


if __name__ == "__main__":
    unittest.main()
