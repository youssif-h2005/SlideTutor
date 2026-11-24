"""Question bank: every question the student has met, stored once."""

import json
import sqlite3

from core import store

_SCHEMA = """
CREATE TABLE IF NOT EXISTS question_bank (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject TEXT NOT NULL,
    topic TEXT NOT NULL DEFAULT '',
    qtype TEXT,
    question TEXT NOT NULL,
    options TEXT,
    correct TEXT,
    explanation TEXT,
    lecture TEXT,
    page INTEGER,
    source_kind TEXT NOT NULL DEFAULT 'lecture',
    difficulty TEXT,
    times_seen INTEGER NOT NULL DEFAULT 0,
    times_correct INTEGER NOT NULL DEFAULT 0,
    created TEXT NOT NULL,
    last_seen TEXT,
    UNIQUE (subject, question)
);
CREATE INDEX IF NOT EXISTS ix_bank_subject ON question_bank(subject, topic);
"""


def _connect():
    conn = store._connect()
    conn.executescript(_SCHEMA)
    return conn


def record(subject, topic, items):
    """Save answered questions into the bank and update their counters."""
    if not subject or not items:
        return
    ts = store._now()
    try:
        with _connect() as conn:
            for it in items:
                q = (it.get("question") or "").strip()
                if not q:
                    continue
                conn.execute(
                    "INSERT OR IGNORE INTO question_bank (subject, topic, qtype, "
                    "question, options, correct, explanation, lecture, page, "
                    "source_kind, created, last_seen) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        subject, (it.get("topic") or topic or "").strip(),
                        it.get("qtype"), q,
                        json.dumps(it.get("options") or {}, ensure_ascii=False),
                        json.dumps(it.get("correct") or [], ensure_ascii=False),
                        it.get("explanation") or "",
                        it.get("lecture") or "", it.get("page"),
                        it.get("source_kind") or "lecture", ts, ts,
                    ),
                )
                conn.execute(
                    "UPDATE question_bank SET times_seen = times_seen + 1, "
                    "times_correct = times_correct + ?, last_seen = ? "
                    "WHERE subject = ? AND question = ?",
                    (1 if it.get("is_correct") else 0, ts, subject, q),
                )
    except sqlite3.Error:
        pass


def count(subject):
    with _connect() as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM question_bank WHERE subject = ?", (subject,)
        ).fetchone()[0]


def questions(subject, topic=None, source_kind=None, limit=20):
    sql = "SELECT * FROM question_bank WHERE subject = ?"
    args = [subject]
    if topic:
        sql += " AND topic = ?"
        args.append(topic)
    if source_kind:
        sql += " AND source_kind = ?"
        args.append(source_kind)
    sql += " ORDER BY RANDOM() LIMIT ?"
    args.append(limit)
    with _connect() as conn:
        rows = conn.execute(sql, args).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["options"] = json.loads(d["options"] or "{}")
        d["correct"] = json.loads(d["correct"] or "[]")
        out.append(d)
    return out
