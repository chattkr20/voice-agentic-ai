"""Pre-written SQL for common LMS questions, and filling a template's slots from a spoken query.

Slots are only ever filled with values that already exist in the database (matched
fuzzily, since Whisper misspells names), so the rendered SQL never contains free text
from the transcript. When a slot can't be filled with exactly one value the caller
should fall back to the Gemini pipeline.
"""
import json
import re
from dataclasses import dataclass

from rapidfuzz import fuzz

TITLES = {"dr", "doctor", "prof", "professor", "mr", "mrs", "ms"}
FUZZY_THRESHOLD = 85     # rapidfuzz ratio a misheard name must reach
SHORT_ALIAS = 4          # aliases this short ("ben", "lee") must match exactly


@dataclass(frozen=True)
class Template:
    sql: str             # slots are written :student, :course, :instructor
    examples: tuple      # how people ask for it; the intent classifier matches queries against these
    slots: tuple = ()


ENROLLMENTS = """FROM students s
JOIN enrollments e ON e.StudentID = s.ID
JOIN courses c ON c.CourseID = e.CourseID"""

# Examples name their slots as {student}, {course} and {instructor}. Queries get the same
# treatment (mask_entities), so matching compares what is asked, not who it is about.
TEMPLATES = {
    "student_gpa": Template(
        "SELECT Name, GPA FROM students WHERE Name = :student",
        ("What GPA does {student} have?", "{student} gpa", "Give me {student}'s grade point average.",
         "How good is {student}'s GPA?", "Look up the GPA for {student}."),
        ("student",)),
    "student_email": Template(
        "SELECT Name, Email FROM students WHERE Name = :student",
        ("Give me {student}'s email.", "What email does {student} use?", "{student} email address",
         "How do I reach {student} by email?", "Look up the email for {student}."),
        ("student",)),
    "student_age": Template(
        "SELECT Name, Age FROM students WHERE Name = :student",
        ("What age is {student}?", "Tell me {student}'s age.", "{student} age",
         "How many years old is {student}?"),
        ("student",)),
    "student_year": Template(
        "SELECT Name, Grade FROM students WHERE Name = :student",
        ("What grade is {student} in?", "Is {student} a freshman?", "What is {student}'s class standing?",
         "What grade level is {student}?", "Is {student} an upperclassman or an underclassman?",
         "Which year of college is {student} in?", "Is {student} a junior or a senior?", "What class year is {student}?"),
        ("student",)),
    "student_courses": Template(
        f"SELECT s.Name, c.CourseID, c.CourseName, e.Status\n{ENROLLMENTS}\nWHERE s.Name = :student",
        ("What is {student} studying this semester?", "List {student}'s courses.",
         "What is {student} signed up for?", "Show the classes for {student}.", "Which courses does {student} have?",
         "What classes is {student} in?", "What is {student} enrolled in?", "Which classes does {student} take?"),
        ("student",)),
    "student_instructors": Template(
        f"SELECT s.Name, c.CourseName, c.Instructor\n{ENROLLMENTS}\nWHERE s.Name = :student",
        ("Who teaches {student}?", "Which professors does {student} have?", "Who is {student}'s teacher?",
         "List the instructors for {student}.", "Which teachers does {student} take classes with?",
         "Which instructor does {student} have?", "Who is teaching {student}?"),
        ("student",)),
    "course_students": Template(
        f"SELECT c.CourseID, c.CourseName, s.Name, e.Status\n{ENROLLMENTS}\nWHERE c.CourseID = :course",
        ("Who takes {course}?", "List the students in {course}.", "Which students signed up for {course}?",
         "Show the roster for {course}.", "Who is in {course}?",
         "Who is registered for {course}?", "Which students take {course}?"),
        ("course",)),
    "course_instructor": Template(
        "SELECT CourseID, CourseName, Instructor FROM courses WHERE CourseID = :course",
        ("Which instructor runs {course}?", "Who's teaching {course}?", "Name the teacher of {course}.",
         "Who leads {course}?", "Which professor has {course}?",
         "Who is the professor of {course}?", "Which instructor teaches {course}?"),
        ("course",)),
    "instructor_courses": Template(
        "SELECT Instructor, CourseID, CourseName FROM courses WHERE Instructor = :instructor",
        ("What does {instructor} teach?", "List the courses taught by {instructor}.",
         "Which courses are {instructor}'s?", "What is {instructor} teaching this term?"),
        ("instructor",)),
    "top_gpa": Template(
        "SELECT Name, GPA FROM students WHERE GPA = (SELECT MAX(GPA) FROM students)",
        ("Who is the best student?", "Who's got the top grade point average?",
         "Which student ranks first by GPA?", "Who is ranked number one by GPA?")),
    "list_students": Template(
        "SELECT Name FROM students ORDER BY Name",
        ("Name every student.", "Show me the student roster.", "Give me the list of students.",
         "Who goes to this school?", "Show all students.", "Who are our students?")),
    "list_courses": Template(
        "SELECT CourseID, CourseName, Instructor FROM courses ORDER BY CourseID",
        ("What classes are available?", "Give me the course catalog.", "Name every class.",
         "Which courses exist?")),
}


@dataclass(frozen=True)
class Answer:
    """Fixed spoken answers. {Column} is a result value (several rows' values become "A, B and C"),
    {student}/{course}/{instructor} is the slot value, and {rows} lists `row` once per result row."""
    one: str                 # exactly one row
    many: str = None         # several rows; None repeats `one` for each row
    none: str = "I couldn't find any matching records."
    row: str = None          # per-row phrase for {rows}, which keeps paired values together


NOT_ENROLLED = "{student} isn't enrolled in any courses."

ANSWERS = {
    "student_gpa": Answer("{Name}'s GPA is {GPA}."),
    "student_email": Answer("{Name}'s email address is {Email}."),
    "student_age": Answer("{Name} is {Age} years old."),
    "student_year": Answer("{Name} is a {Grade}."),
    "student_courses": Answer("{Name} is taking {CourseName}.", "{Name} is taking {CourseName}.", NOT_ENROLLED),
    "student_instructors": Answer("{Name} has {Instructor} for {CourseName}.", "{Name} has {rows}.", NOT_ENROLLED,
                                  row="{Instructor} for {CourseName}"),
    "course_students": Answer("{Name} is enrolled in {CourseName}.", "{Name} are enrolled in {CourseName}.",
                              "No one is enrolled in {course}."),
    "course_instructor": Answer("{CourseName} is taught by {Instructor}."),
    "instructor_courses": Answer("{Instructor} teaches {CourseName}.", "{Instructor} teaches {CourseName}.",
                                 "{instructor} isn't teaching any courses."),
    "top_gpa": Answer("{Name} has the highest GPA, {GPA}.", "{Name} share the highest GPA, {GPA}.",
                      "There are no students."),
    "list_students": Answer("The only student is {Name}.", "The students are {Name}.", "There are no students."),
    "list_courses": Answer("The only course is {CourseName}, taught by {Instructor}.", "The courses are {rows}.",
                           "There are no courses.", row="{CourseName} with {Instructor}"),
}

# Questions no template answers; a query closest to these goes to Gemini.
NO_TEMPLATE = "other"
NO_TEMPLATE_EXAMPLES = (
    "How many students are there?", "What is the mean GPA?", "Which students have a GPA below 3.0?",
    "Who is the oldest student?", "How many students are in each course?",
    "Which students aren't enrolled anywhere?", "Compare the GPAs of {student} and {student}.",
    "Which course has the most students?", "List the seniors with their emails.", "Tell me a joke.",
    "What is the lowest GPA?", "Which students take more than one class?", "Sort the students by age.",
    "How many classes does {instructor} teach?", "What time is it?",
)


# Counting, averaging, filtering and comparing are beyond every template; these go to Gemini.
AGGREGATE_CUES = re.compile(
    r"\b(how many|number of|count|average|mean|total|sum|more than|less than|fewer|above|below|over|under|"
    r"at least|at most|between|compare|versus|vs|higher|lower|most|least|lowest|worst|youngest|oldest|"
    r"each|every student with|sort|rank|order by)\b|\b\d+(\.\d+)?\b")


def asks_for_aggregate(query):
    """True when `query` counts, averages, filters or compares. Course codes ("CS 498") don't count as numbers."""
    # "grade point average" is just GPA, not a request to average anything
    return bool(AGGREGATE_CUES.search(" ".join(normalize(query)).replace("grade point average", "gpa")))


def labeled_examples():
    """(template_id, example) pairs for every template plus the no-template class."""
    pairs = [(template_id, ex) for template_id, t in TEMPLATES.items() for ex in t.examples]
    pairs += [(NO_TEMPLATE, ex) for ex in NO_TEMPLATE_EXAMPLES]
    return [(label, " ".join(normalize(ex))) for label, ex in pairs]


def normalize(text):
    """Lowercase, drop possessives and punctuation, and glue course codes ("CS 498" -> "cs498")."""
    text = text.lower().replace("’", "'")
    text = re.sub(r"'s\b", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\b([a-z]{2,5}) (\d{3})\b", r"\1\2", text)
    return text.split()


def build_vocabulary(conn):
    """Map each slot type to {value used in SQL: [spoken aliases]}, read from the live tables."""
    students = {}
    for (name,) in conn.execute("SELECT Name FROM students"):
        parts = normalize(name)
        students[name] = {" ".join(parts), *parts}
    courses = {}
    for course_id, course_name in conn.execute("SELECT CourseID, CourseName FROM courses"):
        courses[course_id] = {" ".join(normalize(course_id)), " ".join(normalize(course_name))}
    instructors = {}
    for (instructor,) in conn.execute("SELECT DISTINCT Instructor FROM courses"):
        # "Dr. Smith" is said as "Smith", "Doctor Smith", "Professor Smith"...
        instructors[instructor] = {" ".join(w for w in normalize(instructor) if w not in TITLES)}
    return {"student": students, "course": courses, "instructor": instructors}


def find_matches(words, aliases_by_value, skip_after_title=False):
    """Return (value, start, end) for every alias spoken in `words`, matched over same-length windows."""
    matches = []
    for value, aliases in aliases_by_value.items():
        for alias in aliases:
            n = len(alias.split())
            threshold = 100 if len(alias) <= SHORT_ALIAS else FUZZY_THRESHOLD
            for i in range(len(words) - n + 1):
                # "Dr. Smith" names an instructor, not the student Ben Smith
                if skip_after_title and i > 0 and words[i - 1] in TITLES:
                    continue
                if fuzz.ratio(alias, " ".join(words[i:i + n])) >= threshold:
                    matches.append((value, i, i + n))
    return matches


def find_values(query, aliases_by_value, skip_after_title=False):
    """Return every value with an alias spoken in `query`."""
    return {value for value, _, _ in find_matches(normalize(query), aliases_by_value, skip_after_title)}


def mask_entities(query, vocabulary):
    """Normalize `query` and replace each known name with its slot word, as the examples are written:
    "What is Dr. Smith teaching?" -> "what is instructor teaching"."""
    words = normalize(query)
    spans = []
    # a titled "Dr. Smith" span starts earlier and wins; a bare "Smith" ties and goes to the student
    for slot in ("student", "course", "instructor"):
        for _, start, end in find_matches(words, vocabulary[slot], skip_after_title=slot == "student"):
            if slot == "instructor" and start > 0 and words[start - 1] in TITLES:
                start -= 1
            spans.append((start, end, slot))
    masked, i = [], 0
    # earlier spans win overlaps, then longer ones, then slot order above
    for start, end, slot in sorted(spans, key=lambda span: (span[0], span[0] - span[1])):
        if start < i:
            continue
        masked += words[i:start] + [slot]
        i = end
    return " ".join(masked + words[i:])


def fill_slots(query, slots, vocabulary):
    """Return {slot: value} if each slot matches exactly one known value in `query`, else None."""
    values = {}
    for slot in slots:
        found = find_values(query, vocabulary[slot], skip_after_title=slot == "student")
        if len(found) != 1:
            return None
        values[slot] = found.pop()
    return values


def quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def render(template_id, values):
    """Substitute already-validated slot values into the template's SQL. The first line records
    the template and its values, so the answer can be phrased without re-classifying."""
    sql = TEMPLATES[template_id].sql
    for slot, value in values.items():
        sql = sql.replace(f":{slot}", quote(value))
    return f"-- template: {template_id} {json.dumps(values)}\n{sql}"


def parse_template_comment(sql):
    """(template_id, slot values) from render()'s first line, or None for any other SQL."""
    match = re.match(r"-- template: (\w+) (\{.*\})\n", sql or "")
    if not match or match.group(1) not in TEMPLATES:
        return None
    try:
        values = json.loads(match.group(2))
    except ValueError:
        return None
    return match.group(1), values


PLACEHOLDER = re.compile(r"\{([^{}]+)\}")


def spoken_list(values):
    values = list(values)
    return values[0] if len(values) == 1 else ", ".join(values[:-1]) + " and " + values[-1]


def format_value(value):
    """Floats are rounded for speech (3.575 -> 3.58, 4.0 -> 4)."""
    if isinstance(value, float):
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return str(value)


def fill(sentence, columns, rows, slots=None, row=None):
    """Substitute result values into `sentence`; see Answer for what each placeholder means."""
    index = {c: i for i, c in enumerate(columns)}
    slots = slots or {}

    def value(match):
        name = match.group(1)
        if name == "rows":
            return spoken_list(fill(row, columns, [r]) for r in rows)
        if name in index:
            return spoken_list(dict.fromkeys(format_value(r[index[name]]) for r in rows))
        return str(slots[name])

    return PLACEHOLDER.sub(value, sentence)


def fixed_answer(template_id, slots, columns, rows):
    """The template's spoken answer for these rows, or None if a value is missing."""
    answer = ANSWERS[template_id]
    if any(value is None for r in rows for value in r):
        return None
    if not rows:
        return fill(answer.none, columns, rows, slots)
    if len(rows) == 1:
        return fill(answer.one, columns, rows, slots)
    if answer.many is None:
        return " ".join(fill(answer.one, columns, [r], slots) for r in rows)
    return fill(answer.many, columns, rows, slots, answer.row)
