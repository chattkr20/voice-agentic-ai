# import csv
# import os
# import sqlite3
# import pandas as pd
# from pathlib import Path
# from typing import List
# from dotenv import load_dotenv


# from mcp.server.fastmcp import FastMCP
# from mcp.types import TextContent


# from google import genai


# os.chdir(Path(__file__).parent)
# load_dotenv()


# mcp = FastMCP("student-server")


# GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
# client = genai.Client(api_key=GOOGLE_API_KEY)


# MODEL_ID = "gemini-2.5-flash-lite"

# @mcp.tool()
# def get_student_gpa(name: str) -> str:
#     with open("data.csv", newline="") as f:
#         reader = csv.DictReader(f)
#         for row in reader:
#             if row["Name"].lower() == name.lower():
#                 return f"{name}'s GPA is {row['GPA']}"
#     return f"No record found for {name}."

# @mcp.tool()
# def analyze_student_progress(name: str) -> str:
#     with open("data.csv", newline="") as f:
#         reader = csv.DictReader(f)
#         for row in reader:
#             if row["Name"].lower() == name.lower():
#                 gpa = row["GPA"]
#                 prompt = (
#                     f"The student {name} has a GPA of {gpa}. "
#                     f"Say in one sentence whether the student is doing great, average, or needs improvement."
#                 )
#                 response = client.models.generate_content(model=MODEL_ID, contents=prompt)
#                 return response.text.strip()
#     return f"No record found for {name}."

# @mcp.tool()
# def get_sql_from_prompt(p: str) -> str:
#     if not GOOGLE_API_KEY:
#         return "GOOGLE_API_KEY not found. Please check your .env file."

#     df = pd.read_csv("data.csv")
#     schema_str = "\n".join([f"- {col} ({df[col].dtype})" for col in df.columns])
#     preview_str = df.head().to_string(index=False)

#     prompt = f"""
#     You are an expert SQL generator.
#     THE TABLE NAME IS 'students'.
#     Columns:
#     {schema_str}

#     First rows:
#     {preview_str}

#     Generate EXACTLY ONE SQL SELECT statement (no explanation, no markdown, no backticks).
#     Request: "{p}"
#     """
    
#     try:
#         response = client.models.generate_content(model=MODEL_ID, contents=prompt)
#         return response.text.strip()
#     except Exception as e:
#         return f"Error generating SQL: {str(e)}"

# @mcp.tool()
# def run_sql_on_csv(query: str) -> str:

#     query = query.text if isinstance(query, TextContent) else str(query)
#     print(query)

#     try:
#         df = pd.read_csv("data.csv")

#         conn = sqlite3.connect(":memory:")
#         df.to_sql("students", conn, index=False, if_exists="replace")


#         cursor = conn.cursor()
#         cursor.execute(query)
#         rows = cursor.fetchall()
#         columns = [desc[0] for desc in cursor.description]

#         if not rows:
#             return "No results found."

#         result = [", ".join(columns)]
#         for row in rows:
#             result.append(", ".join(str(cell) for cell in row))

#         conn.close()
#         return "\n".join(result)

#     except Exception as e:
#         return f"Error: {e}"

# @mcp.tool()
# def ai_response(question: str, result: List[TextContent]) -> str:
#     text = "\n".join([r.text for r in result])

#     prompt = f"""
#     Question: {question}
#     Extracted Text: {text}
#     Rewrite the extracted text as a single complete sentence.
#     """


#     try:
#         response = client.models.generate_content(model=MODEL_ID, contents=prompt)
#         return response.text.strip()
#     except Exception as e:
#         return f"Error generating response: {str(e)}"

# if __name__ == "__main__":
#     mcp.run(transport="stdio")

import csv
import os
import sqlite3
import sys
import time
import pandas as pd
from pathlib import Path
from typing import List
from dotenv import load_dotenv

from mcp.server.fastmcp import FastMCP
from mcp.types import TextContent
from google import genai

from intent_router import MIN_SIMILARITY
from sql_templates import (
    NO_TEMPLATE, TEMPLATES, asks_for_aggregate, build_vocabulary, fill_slots, fixed_answer, labeled_examples,
    mask_entities, parse_template_comment, render)

os.chdir(Path(__file__).parent)
load_dotenv()

mcp = FastMCP("student-server")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
client = genai.Client(api_key=GOOGLE_API_KEY)

MODEL_ID = "gemini-3.5-flash-lite" # Use your preferred model ID

_router = None  # IntentClassifier, or False once loading it has failed
_writer = None  # AnswerWriter, loaded on first use since it is off by default

@mcp.tool()
def get_student_gpa(name: str) -> str:
    with open("data.csv", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["Name"].lower() == name.lower():
                return f"{name}'s GPA is {row['GPA']}"
    return f"No record found for {name}."

@mcp.tool()
def analyze_student_progress(name: str) -> str:
    with open("data.csv", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["Name"].lower() == name.lower():
                gpa = row["GPA"]
                prompt = (
                    f"The student {name} has a GPA of {gpa}. "
                    f"Say in one sentence whether the student is doing great, average, or needs improvement."
                )
                response = client.models.generate_content(model=MODEL_ID, contents=prompt)
                return response.text.strip()
    return f"No record found for {name}."

def load_router():
    global _router
    if _router is None:
        try:
            from intent_router import IntentClassifier
            _router = IntentClassifier(labeled_examples())
        except Exception as e:
            # stdout is the MCP channel; diagnostics go to stderr
            print(f"Intent classifier unavailable, using Gemini for every query: {e}", file=sys.stderr)
            _router = False
    return _router

def template_sql(p: str):
    """SQL from a pre-written template when the classifier matches one and its slots fill, else None."""
    router = load_router()
    if not router:
        return None
    if asks_for_aggregate(p):
        print("Intent: counting/comparing question -> Gemini", file=sys.stderr)
        return None
    vocabulary = build_vocabulary(get_db())
    try:
        template_id, similarity = router.classify(mask_entities(p, vocabulary))
    except Exception as e:
        print(f"Intent classification failed, using Gemini: {e}", file=sys.stderr)
        return None
    values = None
    if template_id != NO_TEMPLATE and similarity >= MIN_SIMILARITY:
        values = fill_slots(p, TEMPLATES[template_id].slots, vocabulary)
    print(f"Intent: {template_id} ({similarity:.2f}) slots={values} -> "
          f"{'template' if values is not None else 'Gemini'}", file=sys.stderr)
    return None if values is None else render(template_id, values)

@mcp.tool()
def get_sql_from_prompt(p: str) -> str:
    sql = template_sql(p)
    if sql is not None:
        return sql

    # Updated schema to include all LMS tables
    schema = """
    Tables:
    - students (ID, Name, Age, Grade, Email, GPA)
    - courses (CourseID, CourseName, Instructor)
    - enrollments (StudentID, CourseID, Status)
    """
    prompt = f"Given this schema: {schema}\nGenerate only the SQL query for: {p}\nDo not include backticks or markdown."
    
    try:
        response = client.models.generate_content(model=MODEL_ID, contents=prompt)
        return response.text.strip()
    except Exception as e:
        return f"Error generating SQL: {str(e)}"

TABLE_FILES = {"students": "data.csv", "courses": "courses.csv", "enrollments": "enrollments.csv"}

_db = None
_db_mtimes = None

def get_db() -> sqlite3.Connection:
    """Return the shared in-memory database, (re)loading the CSVs only when one has changed on disk."""
    global _db, _db_mtimes
    mtimes = {path: os.path.getmtime(path) for path in TABLE_FILES.values()}
    if _db is None or mtimes != _db_mtimes:
        if _db is not None:
            _db.close()
        _db = sqlite3.connect(":memory:")
        for table, path in TABLE_FILES.items():
            pd.read_csv(path).to_sql(table, _db, index=False, if_exists="replace")
        # generated SQL must not be able to alter the shared tables between queries
        _db.execute("PRAGMA query_only = ON")
        _db_mtimes = mtimes
    return _db

@mcp.tool()
def run_sql_on_csv(query: str) -> str:
    query = query.text if isinstance(query, TextContent) else str(query)

    try:
        cursor = get_db().cursor()
        cursor.execute(query)
        rows = cursor.fetchall()

        if not rows:
            return "No results found."

        columns = [desc[0] for desc in cursor.description]
        result = [", ".join(columns)]
        for row in rows:
            result.append(", ".join(str(cell) for cell in row))

        return "\n".join(result)

    except Exception as e:
        return f"Error: {e}"

def load_writer():
    global _writer
    if _writer is None:
        try:
            from answer_writer import AnswerWriter
            _writer = AnswerWriter()
        except Exception as e:
            print(f"Local answer model unavailable, using Gemini: {e}", file=sys.stderr)
            _writer = False
    return _writer

def query_rows(sql: str):
    """(columns, rows) for `sql` on the shared read-only database, or None if it doesn't run."""
    try:
        cursor = get_db().execute(sql)
        return [d[0] for d in cursor.description], cursor.fetchall()
    except Exception:
        return None

def answer_without_gemini(question: str, sql: str, answer_model: str):
    """A template's fixed answer, or with answer_model="local" the local model's sentence; None means ask Gemini."""
    result = query_rows(sql) if sql else None
    if result is None:
        return None
    columns, rows = result
    template = parse_template_comment(sql)
    if template is not None:
        answer = fixed_answer(*template, columns, rows)
        if answer is not None:
            print(f"Answer: fixed sentence for {template[0]}", file=sys.stderr)
            return answer
    if answer_model != "local":
        return None
    writer = load_writer()
    if not writer:
        return None
    vocabulary = build_vocabulary(get_db())
    known_names = {name for values in vocabulary.values() for value, aliases in values.items()
                   for name in (value, *aliases)}
    started = time.time()
    try:
        answer = writer.answer(question, columns, rows, mask_entities(question, vocabulary), known_names)
    except Exception as e:
        print(f"Local answer model failed, using Gemini: {e}", file=sys.stderr)
        return None
    print(f"Answer: local model {'sentence' if answer else 'rejected -> Gemini'} "
          f"({time.time() - started:.1f}s)", file=sys.stderr)
    return answer

@mcp.tool()
def ai_response(question: str, result: str, sql: str = "", answer_model: str = "gemini") -> str:
    """Phrase the result as one sentence. answer_model is "gemini" (default) or "local"."""
    answer = answer_without_gemini(question, sql, answer_model)
    if answer is not None:
        return answer

    prompt = f"""
    Question: {question}
    Extracted Data: {result}
    Rewrite the extracted data as a single complete sentence that answers the question.
    """
    try:
        response = client.models.generate_content(model=MODEL_ID, contents=prompt)
        return response.text.strip()
    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    get_db()
    load_router()
    mcp.run()