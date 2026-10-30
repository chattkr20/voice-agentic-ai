"""Phrase a SQL result as one spoken sentence with a small local LLM instead of Gemini.

Off by default; the app's "Phrase answers with local model" setting turns it on, and it
only handles queries with no template (templates have fixed answers in sql_templates).

The model (Qwen2.5-0.5B-Instruct, models/answer_writer) only sees the question, the
column names and how many rows came back. It writes a sentence with {Column}
placeholders, such as "{Name}'s GPA is {GPA}.", and code fills in the real values, so
the model can't misread or invent a number or name. Sentences that fail validation
return None and the caller falls back to Gemini.
"""
import os
import re
from pathlib import Path

from sql_templates import PLACEHOLDER, fill

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "models" / "answer_writer"

EMPTY_ANSWER = "I couldn't find any matching records."
MAX_SENTENCE_ROWS = 5   # beyond this, one sentence per row is too long to listen to
MAX_WORDS = 40

SYSTEM_PROMPT = (
    "You turn database results into one short spoken sentence that answers the user's question. "
    "You never see the values. Write {Column} placeholders, using the exact column names given, "
    "wherever a value belongs. Do not write any names or numbers yourself. "
    "When there are several rows, a placeholder stands for a list such as 'A, B and C', so use plural wording. "
    "Reply with the sentence only."
)

# (question, columns, row count, sentence) shown to the model as worked examples
FEW_SHOT = [
    ("How old is Maria?", ["Name", "Age"], 1, "{Name} is {Age} years old."),
    ("Who teaches Organic Chemistry?", ["CourseName", "Instructor"], 1, "{CourseName} is taught by {Instructor}."),
    ("Which students are in Data Structures?", ["CourseName", "Name"], 3,
     "{Name} are enrolled in {CourseName}."),
    ("What is the average GPA?", ["AVG(GPA)"], 1, "The average GPA is {AVG(GPA)}."),
    ("What classes does Tom take?", ["Name", "CourseName", "Status"], 2,
     "{Name} is taking {CourseName}."),
]


def user_prompt(question, columns, row_count):
    rows = "1 row" if row_count == 1 else f"{row_count} rows"
    return f"Question: {question}\nColumns: {', '.join(columns)}\nResult: {rows}"


def check_template(sentence, columns, question, known_names):
    """Return (sentence with placeholders mapped to real column names, cacheable) or None if unusable.

    Every placeholder must be a column. Any number or known name written out literally
    must come from the question; such sentences are specific to this question and not cached.
    """
    sentence = sentence.strip().splitlines()[0].strip() if sentence.strip() else ""
    by_lower = {c.lower(): c for c in columns}
    names = PLACEHOLDER.findall(sentence)
    if not names or any(n.strip().lower() not in by_lower for n in names):
        return None
    sentence = PLACEHOLDER.sub(lambda m: "{" + by_lower[m.group(1).strip().lower()] + "}", sentence)
    literal = PLACEHOLDER.sub(" ", sentence)
    if "{" in literal or "}" in literal or len(sentence.split()) > MAX_WORDS:
        return None
    question_l = question.lower()
    cacheable = True
    for number in re.findall(r"\d+(?:\.\d+)?", literal):
        if number not in question_l:
            return None
        cacheable = False
    for name in known_names:
        if re.search(rf"\b{re.escape(name.lower())}\b", literal.lower()):
            if name.lower() not in question_l:
                return None
            cacheable = False
    return sentence, cacheable


def varying_columns(sentence, columns, rows):
    used = set(PLACEHOLDER.findall(sentence))
    return [c for i, c in enumerate(columns) if c in used and len({row[i] for row in rows}) > 1]


class AnswerWriter:
    def __init__(self, model_dir=DEFAULT_MODEL):
        # read only the local copy; never reach out to the Hub
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        # bf16 measured ~35% faster per token than fp32 on this ARM CPU
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), local_files_only=True, dtype=torch.bfloat16).eval()
        self.cache = {}   # (cache key, columns, singular/plural) -> checked sentence

    def generate(self, question, columns, row_count):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for q, cols, n, sentence in FEW_SHOT:
            messages += [{"role": "user", "content": user_prompt(q, cols, n)},
                         {"role": "assistant", "content": sentence}]
        messages.append({"role": "user", "content": user_prompt(question, columns, row_count)})
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        with self._torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=48, do_sample=False,
                                         pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def template(self, question, columns, row_count, cache_key, known_names):
        """A checked sentence for this question shape, from the cache or freshly generated."""
        key = (cache_key, tuple(columns), row_count == 1)
        if key in self.cache:
            return self.cache[key]
        checked = check_template(self.generate(question, columns, row_count), columns, question, known_names)
        if checked is None:
            return None
        sentence, cacheable = checked
        if cacheable:
            self.cache[key] = sentence
        return sentence

    def answer(self, question, columns, rows, cache_key, known_names=()):
        """One spoken sentence for the result, or None when the caller should ask Gemini instead."""
        if not rows:
            return EMPTY_ANSWER
        if any(value is None for row in rows for value in row):
            return None
        sentence = self.template(question, columns, len(rows), cache_key, known_names)
        if sentence is None:
            return None
        if len(rows) == 1 or len(varying_columns(sentence, columns, rows)) <= 1:
            return fill(sentence, columns, rows)
        # several columns vary together (who takes what with whom): keep each row's values paired
        if len(rows) > MAX_SENTENCE_ROWS:
            return None
        sentence = self.template(question, columns, 1, cache_key, known_names)
        if sentence is None:
            return None
        return " ".join(fill(sentence, columns, [row]) for row in rows)
