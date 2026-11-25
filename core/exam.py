"""Exam mode: build a mock exam from lecture slides and grade it.

MCQ grading is deterministic (done in code, never by the model).
Short-answer grading asks the LLM for a score against a rubric and is
always labelled "AI-graded" in the UI.

This module does not import Streamlit, so it can be tested on its own.
"""

from core.generate import parse_json_loose

MAX_CHARS_PER_LECTURE = 6000


def build_exam_prompt(lecture_texts, n_mcq, n_short):
    """lecture_texts: {lecture name: combined text}. Returns the prompt."""

    parts = []
    for lecture, text in lecture_texts.items():
        parts.append(f"=== Lecture: {lecture} ===\n{text[:MAX_CHARS_PER_LECTURE]}")
    material = "\n\n".join(parts)

    return f"""You are a strict but fair university examiner.
Write a mock exam from the lecture material below only.

Rules:
- {n_mcq} multiple-choice questions: 4 choices each, exactly one correct.
- {n_short} short-answer questions: a question plus a short model answer
  (2-4 sentences) taken from the material.
- Cover the lectures evenly. Test understanding, not trick wording.
- Every question records which lecture it came from.
- Reply with ONLY valid JSON, no markdown fences:

{{
  "mcq": [
    {{"question": "...", "choices": ["...", "...", "...", "..."],
      "answer": 0, "lecture": "exact lecture name"}}
  ],
  "short": [
    {{"question": "...", "model_answer": "...", "lecture": "exact lecture name"}}
  ]
}}

Lecture material:
{material}
"""


def parse_exam(text):
    """Parse the model's exam JSON into {"mcq": [...], "short": [...]}."""

    data = parse_json_loose(text)

    if not isinstance(data, dict):
        raise ValueError("The exam did not come back as JSON.")

    mcq = []
    for q in data.get("mcq", []):
        try:
            choices = [str(c) for c in q["choices"]][:4]
            if len(choices) < 2:
                continue
            answer = int(q["answer"])
            if not 0 <= answer < len(choices):
                continue
            mcq.append({
                "question": str(q["question"]),
                "choices": choices,
                "answer": answer,
                "lecture": str(q.get("lecture", "")),
            })
        except (KeyError, TypeError, ValueError):
            continue

    short = []
    for q in data.get("short", []):
        try:
            short.append({
                "question": str(q["question"]),
                "model_answer": str(q["model_answer"]),
                "lecture": str(q.get("lecture", "")),
            })
        except (KeyError, TypeError):
            continue

    if not mcq and not short:
        raise ValueError("The exam came back empty. Try generating it again.")

    return {"mcq": mcq, "short": short}


def build_short_grading_prompt(question, model_answer, student_answer):
    return f"""You are grading one short exam answer against the model answer.

Question: {question}
Model answer: {model_answer}
Student answer: {student_answer}

Score the student from 0 to 100:
- 100: correct and complete.
- 70-90: correct main idea, missing detail.
- 40-60: partly correct.
- 0-30: wrong or empty.

Reply with ONLY valid JSON, no markdown fences:
{{"score": 0, "feedback": "one or two sentences, kind and specific"}}
"""


def parse_short_grade(text):
    """-> {"score": int|None, "feedback": str}. score None = could not grade."""

    try:
        data = parse_json_loose(text)
        score = int(data["score"])
        score = max(0, min(100, score))
        return {"score": score, "feedback": str(data.get("feedback", ""))}
    except Exception:
        return {"score": None, "feedback": ""}


def weak_topics(exam, mcq_results, short_results):
    """Per-lecture score -> weakest first: [{lecture, correct, total, pct}]."""

    per = {}

    def bump(lecture, ok):
        slot = per.setdefault(lecture or "(unknown lecture)", [0, 0])
        slot[1] += 1
        if ok:
            slot[0] += 1

    for q, res in zip(exam["mcq"], mcq_results):
        bump(q["lecture"], bool(res))
    for q, res in zip(exam["short"], short_results):
        bump(q["lecture"], res is not None and res >= 60)

    rows = [
        {"lecture": lec, "correct": c, "total": t,
         "pct": round(100 * c / t) if t else 0}
        for lec, (c, t) in per.items()
    ]
    rows.sort(key=lambda r: r["pct"])
    return rows
