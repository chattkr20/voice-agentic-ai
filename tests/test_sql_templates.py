"""Unit tests for sql_templates: slot filling and rendering against the real LMS CSVs (no model)."""
import sqlite3
import sys
import unittest
from pathlib import Path

import pandas as pd

LMS = Path(__file__).resolve().parent.parent / "MCP_LMS" / "MCP_Complete_Final"
sys.path.insert(0, str(LMS))

from sql_templates import (  # noqa: E402
    ANSWERS, TEMPLATES, asks_for_aggregate, build_vocabulary, fill, fill_slots, fixed_answer, format_value,
    labeled_examples, mask_entities, normalize, parse_template_comment, render, spoken_list)


def lms_db():
    conn = sqlite3.connect(":memory:")
    for table, path in {"students": "data.csv", "courses": "courses.csv", "enrollments": "enrollments.csv"}.items():
        pd.read_csv(LMS / path).to_sql(table, conn, index=False)
    return conn


class NormalizeTest(unittest.TestCase):
    def test_possessives_punctuation_and_course_codes(self):
        self.assertEqual(normalize("What's Alice’s GPA?"), ["what", "alice", "gpa"])
        self.assertEqual(normalize("Who's in CS 498?"), ["who", "in", "cs498"])
        self.assertEqual(normalize("cs-441"), ["cs441"])


class FillSlotsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = lms_db()
        cls.vocab = build_vocabulary(cls.conn)

    def fill(self, query, slot):
        result = fill_slots(query, (slot,), self.vocab)
        return None if result is None else result[slot]

    def test_student_by_full_first_and_misheard_name(self):
        self.assertEqual(self.fill("What is Alice Johnson's GPA?", "student"), "Alice Johnson")
        self.assertEqual(self.fill("how old is carla", "student"), "Carla Gomez")
        self.assertEqual(self.fill("what's Carla Gomes's email", "student"), "Carla Gomez")

    def test_course_by_code_or_name(self):
        self.assertEqual(self.fill("Who is enrolled in CS 498?", "course"), "CS498")
        self.assertEqual(self.fill("who teaches applied machine learning", "course"), "CS441")
        self.assertEqual(self.fill("students taking symbolic logic", "course"), "PHIL202")

    def test_instructor_with_or_without_title(self):
        self.assertEqual(self.fill("What does Dr. Smith teach?", "instructor"), "Dr. Smith")
        self.assertEqual(self.fill("which courses does professor lewis teach", "instructor"), "Dr. Lewis")

    def test_title_keeps_instructor_out_of_student_slot(self):
        self.assertIsNone(self.fill("Which students does Dr. Smith teach?", "student"))
        self.assertEqual(self.fill("What is Smith's GPA?", "student"), "Ben Smith")

    def test_missing_or_ambiguous_values_fall_back(self):
        self.assertIsNone(self.fill("What is the student's GPA?", "student"))
        self.assertIsNone(self.fill("Compare Alice's and Ben's GPA", "student"))
        self.assertIsNone(self.fill("who is in CS 999", "course"))
        # short aliases must match exactly, so "been" is not Ben
        self.assertIsNone(self.fill("has anyone been enrolled", "student"))


class MaskEntitiesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vocab = build_vocabulary(lms_db())

    def test_names_become_slot_words(self):
        self.assertEqual(mask_entities("What is David Lee's email address?", self.vocab), "what is student email address")
        self.assertEqual(mask_entities("Who is enrolled in CS 498?", self.vocab), "who is enrolled in course")
        self.assertEqual(mask_entities("Who teaches Applied Machine Learning?", self.vocab), "who teaches course")
        self.assertEqual(mask_entities("Compare Alice's and Ben's GPA.", self.vocab), "compare student and student gpa")

    def test_titled_name_is_the_instructor_and_bare_name_the_student(self):
        self.assertEqual(mask_entities("What courses does Dr. Smith teach?", self.vocab), "what courses does instructor teach")
        self.assertEqual(mask_entities("What is Smith's GPA?", self.vocab), "what is student gpa")

    def test_examples_use_the_same_slot_words(self):
        self.assertIn(("student_gpa", "what gpa does student have"), labeled_examples())


class AggregateTest(unittest.TestCase):
    def test_counting_filtering_and_comparing_go_to_gemini(self):
        for query in ("How many students are there?", "What's the average age?", "GPA above 3.5",
                      "Compare Alice and Ben", "Who is the youngest student?", "Who has the lowest GPA?"):
            with self.subTest(query):
                self.assertTrue(asks_for_aggregate(query))

    def test_lookups_and_course_codes_do_not(self):
        for query in ("Who is enrolled in CS 498?", "What is Ben's grade point average?",
                      "Who has the highest GPA?", "Which year is Carla in?"):
            with self.subTest(query):
                self.assertFalse(asks_for_aggregate(query))


class RenderTest(unittest.TestCase):
    def test_every_template_runs_with_a_real_value(self):
        conn = lms_db()
        values = {"student": "David Lee", "course": "CS498", "instructor": "Dr. Smith"}
        for template_id, template in TEMPLATES.items():
            with self.subTest(template_id):
                sql = render(template_id, {slot: values[slot] for slot in template.slots})
                self.assertTrue(sql.startswith(f"-- template: {template_id} "))
                self.assertNotIn(":", sql.split("\n", 1)[1])
                self.assertTrue(conn.execute(sql).fetchall())

    def test_quotes_are_escaped(self):
        sql = render("student_gpa", {"student": "Shaquille O'Neal"})
        self.assertIn("'Shaquille O''Neal'", sql)


    def test_comment_round_trips_template_and_values(self):
        sql = render("course_students", {"course": "CS498"})
        self.assertEqual(parse_template_comment(sql), ("course_students", {"course": "CS498"}))
        self.assertIsNone(parse_template_comment("SELECT AVG(GPA) FROM students"))
        self.assertIsNone(parse_template_comment('-- template: drop_tables {}\nSELECT 1'))


def run(conn, template_id, values):
    sql = render(template_id, values)
    cursor = conn.execute(sql)
    return fixed_answer(*parse_template_comment(sql), [d[0] for d in cursor.description], cursor.fetchall())


class FixedAnswerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = lms_db()

    def test_every_template_has_an_answer(self):
        self.assertEqual(set(ANSWERS), set(TEMPLATES))

    def test_single_row(self):
        self.assertEqual(run(self.conn, "student_year", {"student": "David Lee"}), "David Lee is a Senior.")
        self.assertEqual(run(self.conn, "course_instructor", {"course": "PHIL202"}), "Symbolic Logic is taught by Dr. Lewis.")
        self.assertEqual(run(self.conn, "top_gpa", {}), "Carla Gomez has the highest GPA, 3.9.")

    def test_several_rows_become_a_list(self):
        self.assertEqual(run(self.conn, "course_students", {"course": "CS498"}),
                         "Alice Johnson and David Lee are enrolled in Cloud Data Management.")
        self.assertEqual(run(self.conn, "list_students", {}),
                         "The students are Alice Johnson, Ben Smith, Carla Gomez and David Lee.")

    def test_paired_values_stay_paired(self):
        self.assertEqual(run(self.conn, "student_instructors", {"student": "David Lee"}),
                         "David Lee has Dr. Smith for Cloud Data Management and Dr. Lewis for Symbolic Logic.")

    def test_empty_result_names_the_slot(self):
        self.assertEqual(run(self.conn, "student_courses", {"student": "Carla Gomez"}),
                         "Carla Gomez isn't enrolled in any courses.")

    def test_every_template_fills_completely(self):
        values = {"student": "David Lee", "course": "CS498", "instructor": "Dr. Smith"}
        for template_id, template in TEMPLATES.items():
            with self.subTest(template_id):
                answer = run(self.conn, template_id, {slot: values[slot] for slot in template.slots})
                self.assertNotIn("{", answer)

    def test_missing_value_defers_to_gemini(self):
        self.assertIsNone(fixed_answer("student_gpa", {}, ["Name", "GPA"], [("Alice Johnson", None)]))


class FillTest(unittest.TestCase):
    def test_spoken_list_and_numbers(self):
        self.assertEqual(spoken_list(["A"]), "A")
        self.assertEqual(spoken_list(["A", "B", "C"]), "A, B and C")
        self.assertEqual(format_value(3.575), "3.58")
        self.assertEqual(format_value(4.0), "4")
        self.assertEqual(format_value(18), "18")

    def test_repeated_values_are_said_once(self):
        rows = [("Dr. Smith", "Cloud"), ("Dr. Smith", "Logic")]
        self.assertEqual(fill("{Instructor} teaches {Course}.", ["Instructor", "Course"], rows),
                         "Dr. Smith teaches Cloud and Logic.")


if __name__ == "__main__":
    unittest.main()
