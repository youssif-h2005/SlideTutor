"""Local database for the Study Assistant (SQLite).

Stores everything the student produces: quiz answers (with the explanation),
questions asked in Explain Topic, and per-subject settings.
Lives in user_data/study.db, so it survives restarts. Does not import Streamlit.
"""

import json
import sqlite3
import time
import uuid
from pathlib import Path

from core import context

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "user_data" / "study.db"     # default, when no visitor is set

_SCHEMA = """
CREATE TABLE IF NOT EXISTS quiz_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch TEXT NOT NULL,
    subject TEXT NOT NULL,
    ts TEXT NOT NULL,
    topic TEXT NOT NULL DEFAULT '',
    qtype TEXT,
    question TEXT NOT NULL,
    options TEXT,
    correct TEXT,
    chosen TEXT,
    is_correct INTEGER NOT NULL,
    explanation TEXT,
    lecture TEXT,
    page INTEGER
);
CREATE INDEX IF NOT EXISTS ix_quiz_subject ON quiz_attempts(subject);

CREATE TABLE IF NOT EXISTS explains (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject TEXT NOT NULL,
    ts TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT,
    mode TEXT
);
CREATE INDEX IF NOT EXISTS ix_explains_subject ON explains(subject);

CREATE TABLE IF NOT EXISTS settings (
    subject TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT,
    PRIMARY KEY (subject, key)
);

CREATE TABLE IF NOT EXISTS cards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject TEXT NOT NULL,
    topic TEXT NOT NULL DEFAULT '',
    point TEXT NOT NULL,
    lecture TEXT,
    page INTEGER,
    importance TEXT,
    due TEXT NOT NULL,
    step INTEGER NOT NULL DEFAULT -1,
    reps INTEGER NOT NULL DEFAULT 0,
    lapses INTEGER NOT NULL DEFAULT 0,
    last_review TEXT,
    created TEXT NOT NULL,
    UNIQUE (subject, point)
);
CREATE INDEX IF NOT EXISTS ix_cards_due ON cards(subject, due);
"""


def db_path():
    """The database of the visitor this thread is serving."""

    return context.path("study.db") or DB_PATH


def _connect():
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    return conn


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------- writes

def save_quiz_batch(subject, topic, items):
    """items: dicts with qtype, question, options, correct, chosen,
    is_correct, explanation, lecture, page."""

    if not subject or not items:
        return

    batch = uuid.uuid4().hex[:12]
    ts = _now()

    rows = [
        (
            batch, subject, ts, (it.get("topic") or topic or "").strip(),
            it.get("qtype"), it["question"],
            json.dumps(it.get("options") or {}, ensure_ascii=False),
            json.dumps(it.get("correct") or [], ensure_ascii=False),
            json.dumps(it.get("chosen") or [], ensure_ascii=False),
            1 if it.get("is_correct") else 0,
            it.get("explanation") or "",
            it.get("lecture") or "", it.get("page"),
        )
        for it in items
    ]

    with _connect() as conn:
        conn.executemany(
            "INSERT INTO quiz_attempts (batch, subject, ts, topic, qtype, "
            "question, options, correct, chosen, is_correct, explanation, "
            "lecture, page) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )


def log_explain(subject, question, answer, mode):
    if not subject:
        return

    with _connect() as conn:
        conn.execute(
            "INSERT INTO explains (subject, ts, question, answer, mode) "
            "VALUES (?,?,?,?,?)",
            (subject, _now(), question, answer, mode),
        )


# ----------------------------------------------------------------- reads

def overall_stats(subject):
    with _connect() as conn:
        q = conn.execute(
            "SELECT COUNT(*) AS total, COALESCE(SUM(is_correct),0) AS correct, "
            "COUNT(DISTINCT batch) AS quizzes, MAX(ts) AS last_ts "
            "FROM quiz_attempts WHERE subject=?",
            (subject,),
        ).fetchone()
        e = conn.execute(
            "SELECT COUNT(*) AS n FROM explains WHERE subject=?", (subject,)
        ).fetchone()

    return {
        "total": q["total"],
        "correct": q["correct"],
        "quizzes": q["quizzes"],
        "last_ts": q["last_ts"],
        "explains": e["n"],
    }


def topic_stats(subject):
    """Accuracy per topic, weakest first."""

    with _connect() as conn:
        rows = conn.execute(
            "SELECT CASE WHEN topic='' THEN '(no topic)' ELSE LOWER(topic) END AS topic, "
            "COUNT(*) AS total, SUM(is_correct) AS correct "
            "FROM quiz_attempts WHERE subject=? GROUP BY 1",
            (subject,),
        ).fetchall()

    out = [
        {
            "topic": r["topic"],
            "total": r["total"],
            "correct": r["correct"],
            "accuracy": round(100 * r["correct"] / r["total"]),
        }
        for r in rows
    ]
    out.sort(key=lambda r: (r["accuracy"], -r["total"]))
    return out


def daily_stats(subject):
    with _connect() as conn:
        rows = conn.execute(
            "SELECT substr(ts,1,10) AS day, COUNT(*) AS total, "
            "SUM(is_correct) AS correct FROM quiz_attempts "
            "WHERE subject=? GROUP BY 1 ORDER BY 1",
            (subject,),
        ).fetchall()

    return [
        {
            "day": r["day"],
            "total": r["total"],
            "accuracy": round(100 * r["correct"] / r["total"]),
        }
        for r in rows
    ]


def recent_mistakes(subject, limit=30):
    """Wrong answers, newest first, one entry per distinct question."""

    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM quiz_attempts WHERE subject=? "
            "ORDER BY id DESC",
            (subject,),
        ).fetchall()

    seen, out = set(), []

    for r in rows:
        if r["question"] in seen:
            continue
        seen.add(r["question"])
        if r["is_correct"]:
            continue  # the latest try was right: no longer a mistake
        out.append(
            {
                "ts": r["ts"],
                "topic": r["topic"],
                "question": r["question"],
                "options": json.loads(r["options"] or "{}"),
                "correct": json.loads(r["correct"] or "[]"),
                "chosen": json.loads(r["chosen"] or "[]"),
                "explanation": r["explanation"],
                "lecture": r["lecture"],
                "page": r["page"],
            }
        )
        if len(out) >= limit:
            break

    return out


def recent_explains(subject, limit=20):
    with _connect() as conn:
        rows = conn.execute(
            "SELECT ts, question, mode FROM explains WHERE subject=? "
            "ORDER BY id DESC LIMIT ?",
            (subject, limit),
        ).fetchall()

    return [dict(r) for r in rows]


# -------------------------------------------------------------- settings

def get_setting(subject, key, default=None):
    with _connect() as conn:
        row = conn.execute(
            "SELECT value FROM settings WHERE subject=? AND key=?",
            (subject or "", key),
        ).fetchone()

    if not row:
        return default

    value = json.loads(row["value"])
    return default if value is None else value


def set_setting(subject, key, value):
    with _connect() as conn:
        conn.execute(
            "INSERT INTO settings (subject, key, value) VALUES (?,?,?) "
            "ON CONFLICT(subject, key) DO UPDATE SET value=excluded.value",
            (subject or "", key, json.dumps(value, ensure_ascii=False)),
        )


# -------------------------------------------------------------- cleaning

def reset_subject(subject):
    """Delete all progress of one subject (its PDFs are not touched here)."""

    with _connect() as conn:
        for table in ("quiz_attempts", "explains", "settings", "cards"):
            conn.execute(f"DELETE FROM {table} WHERE subject=?", (subject,))


def reset_progress_only(subject):
    """Delete quiz results and history, keep the subject's settings."""

    with _connect() as conn:
        for table in ("quiz_attempts", "explains", "cards"):
            conn.execute(f"DELETE FROM {table} WHERE subject=?", (subject,))


def wipe_all():
    with _connect() as conn:
        for table in ("quiz_attempts", "explains", "settings", "cards"):
            conn.execute(f"DELETE FROM {table}")
