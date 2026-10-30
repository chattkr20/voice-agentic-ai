"""Held-out routing check for intent_router + sql_templates, run with the real local encoder.

Skipped when models/intent_encoder hasn't been downloaded. None of these queries appear in
the template examples, and they use the real student/course/instructor names, which the
examples deliberately avoid.
"""
import sqlite3
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LMS = ROOT / "MCP_LMS" / "MCP_Complete_Final"
sys.path.insert(0, str(LMS))

from intent_router import DEFAULT_MODEL, MIN_SIMILARITY  # noqa: E402
from sql_templates import (  # noqa: E402
    NO_TEMPLATE, TEMPLATES, asks_for_aggregate, build_vocabulary, fill_slots, labeled_examples, mask_entities)

# (spoken query, template that should answer it, or NO_TEMPLATE for Gemini)
CASES = [
    ("What is Alice Johnson's GPA?", "student_gpa"),
    ("what's carla's gpa", "student_gpa"),
    ("Tell me the grade point average of Ben Smith.", "student_gpa"),
    ("What is David Lee's email address?", "student_email"),
    ("how can I email Alice", "student_email"),
    ("How old is Ben Smith?", "student_age"),
    ("What's Carla Gomez's age?", "student_age"),
    ("What year is David Lee in?", "student_year"),
    ("Is Alice a sophomore or a junior?", "student_year"),
    ("What classes is David Lee taking?", "student_courses"),
    ("Which courses is Ben enrolled in?", "student_courses"),
    ("Which instructor is teaching Alice Johnson?", "student_instructors"),
    ("Who are David's professors?", "student_instructors"),
    ("Who is enrolled in CS 498?", "course_students"),
    ("Which students are taking Symbolic Logic?", "course_students"),
    ("Who teaches Applied Machine Learning?", "course_instructor"),
    ("Who is the instructor for CS441?", "course_instructor"),
    ("What courses does Dr. Smith teach?", "instructor_courses"),
    ("Which classes is Dr Lewis teaching?", "instructor_courses"),
    ("Who has the highest GPA?", "top_gpa"),
    ("Which student has the best grades?", "top_gpa"),
    ("List all the students.", "list_students"),
    ("Who are the students?", "list_students"),
    ("What courses are offered?", "list_courses"),
    ("Show me every course.", "list_courses"),
    ("What is the average GPA of all students?", NO_TEMPLATE),
    ("How many students are enrolled in more than one course?", NO_TEMPLATE),
    ("Which students have a GPA above 3.5?", NO_TEMPLATE),
    ("What's the weather like today?", NO_TEMPLATE),
    ("Who is the youngest student?", NO_TEMPLATE),
    ("How many courses does Dr. Jones teach and who is in them?", NO_TEMPLATE),
    ("Compare Alice's and Ben's GPA.", NO_TEMPLATE),
]


# Written after tuning on CASES and before ever being run, so this is the honest accuracy check.
FRESH_CASES = [
    ("Can you tell me Ben's GPA", "student_gpa"),
    ("Pull up David Lee's GPA please", "student_gpa"),
    ("I need Carla Gomez's email", "student_email"),
    ("what's the email for ben smith", "student_email"),
    ("how old is david", "student_age"),
    ("Alice Johnson's age please", "student_age"),
    ("Is Ben Smith a junior?", "student_year"),
    ("which year is carla in", "student_year"),
    ("What is Alice Johnson enrolled in?", "student_courses"),
    ("Show me David's classes", "student_courses"),
    ("Which professors teach Ben Smith?", "student_instructors"),
    ("who teaches carla gomez", "student_instructors"),
    ("Who's taking Cloud Data Management?", "course_students"),
    ("list everyone in PHIL 202", "course_students"),
    ("who's the professor for symbolic logic", "course_instructor"),
    ("Which instructor teaches CS 498?", "course_instructor"),
    ("What does Dr. Jones teach?", "instructor_courses"),
    ("list professor lewis's classes", "instructor_courses"),
    ("Who's the top student by GPA?", "top_gpa"),
    ("which student has the highest grade point average", "top_gpa"),
    ("Give me all the student names", "list_students"),
    ("show the students", "list_students"),
    ("list every class", "list_courses"),
    ("what courses do we have", "list_courses"),
    ("How many students are enrolled in CS 498?", NO_TEMPLATE),
    ("What's the average age of students?", NO_TEMPLATE),
    ("Which students are seniors?", NO_TEMPLATE),
    ("Who has the lowest GPA?", NO_TEMPLATE),
    ("Is Alice's GPA higher than Carla's?", NO_TEMPLATE),
    ("Play some music", NO_TEMPLATE),
    ("How many students does Dr. Smith teach?", NO_TEMPLATE),
]


def lms_db():
    conn = sqlite3.connect(":memory:")
    for table, path in {"students": "data.csv", "courses": "courses.csv", "enrollments": "enrollments.csv"}.items():
        pd.read_csv(LMS / path).to_sql(table, conn, index=False)
    return conn


def route(classifier, vocabulary, query, min_similarity):
    """The template server.template_sql would use for `query`, or NO_TEMPLATE for Gemini."""
    if asks_for_aggregate(query):
        return NO_TEMPLATE
    template_id, similarity = classifier.classify(mask_entities(query, vocabulary))
    if template_id == NO_TEMPLATE or similarity < min_similarity:
        return NO_TEMPLATE
    if fill_slots(query, TEMPLATES[template_id].slots, vocabulary) is None:
        return NO_TEMPLATE
    return template_id


@unittest.skipUnless((DEFAULT_MODEL / "model.safetensors").exists(), "intent encoder not downloaded")
class HeldOutRoutingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from intent_router import IntentClassifier
        cls.classifier = IntentClassifier(labeled_examples())
        cls.vocabulary = build_vocabulary(lms_db())

    def check(self, cases, min_accuracy):
        routed = [(query, expected, route(self.classifier, self.vocabulary, query, MIN_SIMILARITY))
                  for query, expected in cases]
        for query, expected, got in routed:
            with self.subTest(query):
                # a miss may fall back to Gemini, but must never run the wrong template
                self.assertIn(got, (expected, NO_TEMPLATE))
        accuracy = sum(got == expected for _, expected, got in routed) / len(routed)
        self.assertGreaterEqual(accuracy, min_accuracy)

    def test_tuning_queries(self):
        self.check(CASES, 0.9)

    def test_fresh_queries(self):
        self.check(FRESH_CASES, 0.9)


if __name__ == "__main__":
    unittest.main()
