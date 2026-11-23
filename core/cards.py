"""Flashcard review schedule (spaced repetition).

Every key point the student generates becomes a card. The student rates
each review (again / hard / good / easy) and the card comes back after a
number of days taken from a list the student chooses (default 1,3,7,14,30).
Does not import Streamlit.
"""

import re
import time
from datetime import date, timedelta

from core import store

DEFAULT_INTERVALS = [1, 3, 7, 14, 30]
GRADES = ("again", "hard", "good", "easy")


def parse_intervals(text):
    parts = [p for p in re.split(r"[,\s;]+", (text or "").strip()) if p]

    if not parts or len(parts) > 10:
        raise ValueError("Write 1 to 10 numbers, for example: 1, 3, 7, 14, 30")

    try:
        nums = [int(p) for p in parts]
    except ValueError:
        raise ValueError("Use whole numbers of days only.")

    if any(n < 1 or n > 365 for n in nums):
        raise ValueError("Each interval must be between 1 and 365 days.")

    return sorted(set(nums))


def next_step(step, grade, intervals):
    """Return (new_step, days_until_due). step -1 = new or forgotten."""

    last = len(intervals) - 1

    if grade == "again":
        return -1, 0
    if grade == "hard":
        new = max(step, 0)
    elif grade == "good":
        new = min(step + 1, last)
    elif grade == "easy":
        new = min(step + 2, last)
    else:
        raise ValueError(f"Unknown grade: {grade}")

    return new, intervals[new]


def _today():
    return time.strftime("%Y-%m-%d")


def add_cards(subject, topic, cards):
    """cards: dicts with point, lecture, page, importance. Returns how many are new."""

    if not subject or not cards:
        return 0

    today = _today()
    now = time.strftime("%Y-%m-%d %H:%M:%S")

    with store._connect() as conn:
        before = conn.total_changes

        conn.executemany(
            "INSERT OR IGNORE INTO cards (subject, topic, point, lecture, page, "
            "importance, due, step, created) VALUES (?,?,?,?,?,?,?,-1,?)",
            [
                (
                    subject, (topic or "").strip(), c["point"],
                    c.get("lecture") or "", c.get("page"),
                    c.get("importance") or "medium", today, now,
                )
                for c in cards
                if c.get("point")
            ],
        )

        return conn.total_changes - before


def due_cards(subject, limit=1):
    with store._connect() as conn:
        rows = conn.execute(
            "SELECT * FROM cards WHERE subject=? AND due<=? "
            "ORDER BY due, COALESCE(last_review,''), id LIMIT ?",
            (subject, _today(), limit),
        ).fetchall()

    return [dict(r) for r in rows]


def counts(subject):
    today = _today()

    with store._connect() as conn:
        total = conn.execute(
            "SELECT COUNT(*) AS n FROM cards WHERE subject=?", (subject,)
        ).fetchone()["n"]
        due = conn.execute(
            "SELECT COUNT(*) AS n FROM cards WHERE subject=? AND due<=?",
            (subject, today),
        ).fetchone()["n"]
        nxt = conn.execute(
            "SELECT MIN(due) AS d FROM cards WHERE subject=? AND due>?",
            (subject, today),
        ).fetchone()["d"]

    return {"total": total, "due": due, "next_due": nxt}


def review(card_id, grade, intervals):
    with store._connect() as conn:
        row = conn.execute(
            "SELECT step FROM cards WHERE id=?", (card_id,)
        ).fetchone()

        if row is None:
            return None

        step, days = next_step(row["step"], grade, intervals)
        due = (date.today() + timedelta(days=days)).isoformat()

        conn.execute(
            "UPDATE cards SET step=?, due=?, reps=reps+1, "
            "lapses=lapses+?, last_review=? WHERE id=?",
            (
                step, due, 1 if grade == "again" else 0,
                time.strftime("%Y-%m-%d %H:%M:%S"), card_id,
            ),
        )

    return due
