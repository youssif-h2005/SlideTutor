"""Study planner: spread the lectures over the days left before an exam.

Pure date math, no AI: deterministic and free. The plan is stored as JSON
in the settings table (one plan per subject), with a done flag per task.

    {"exam_date": "2026-12-20", "days": [{"date": "2026-12-10",
       "items": [{"text": "Lecture 1", "done": false}, ...]}, ...]}

This module does not import Streamlit, so it can be tested on its own.
"""

import datetime as dt
import hashlib


def build_plan(lectures, exam_date, today=None, max_per_day=2):
    """Spread lectures over the days from today until the day before the exam.

    The exam day itself is left free. If there are more days than needed,
    the last study day becomes a full review day. Returns a plan dict,
    or raises ValueError when there is no time left.
    """

    today = today or dt.date.today()

    if isinstance(exam_date, str):
        exam_date = dt.date.fromisoformat(exam_date)

    days_left = (exam_date - today).days

    if days_left < 1:
        raise ValueError(
            "The exam date is today or in the past - pick a future date."
        )

    lectures = [str(l) for l in lectures if str(l).strip()]

    if not lectures:
        raise ValueError("This subject has no lectures to plan yet.")

    study_days = min(days_left, max(1, -(-len(lectures) // max_per_day)))

    days = []
    queue = list(lectures)

    for i in range(days_left):
        date = today + dt.timedelta(days=i)
        items = []

        if i < study_days:
            take = queue[:max_per_day]
            queue = queue[max_per_day:]
            items = [{"text": t, "done": False} for t in take]
            if not queue and i == study_days - 1 and study_days < days_left:
                pass  # a later day becomes the review day
        if not items and i >= study_days:
            items = [{"text": "Review everything you marked hard", "done": False}]

        days.append({"date": date.isoformat(), "items": items})

    # make sure nothing was left out (very short timelines)
    while queue:
        for day in reversed(days):
            if len(day["items"]) < max_per_day + 1:
                day["items"].append({"text": queue.pop(0), "done": False})
                if not queue:
                    break
        else:
            days[-1]["items"].extend(
                {"text": t, "done": False} for t in queue
            )
            queue = []

    return {"exam_date": exam_date.isoformat(), "days": days}


def plan_fingerprint(plan):
    """A short id for this exact plan.

    The task checkboxes are widgets, and a widget keeps its value while its
    key stays the same. Rebuilding a plan over the same day numbers reused
    the old keys, so the new plan opened with the previous plan's ticks.
    Keying the boxes by this fingerprint gives a rebuilt plan fresh boxes.
    """

    parts = [str(plan.get("exam_date") or "")]

    for day in plan.get("days", []):
        parts.append(str(day.get("date")))
        for item in day.get("items", []):
            parts.append(str(item.get("text")))

    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:10]


def plan_progress(plan):
    """(done, total) across all tasks."""

    done = total = 0
    for day in plan.get("days", []):
        for item in day.get("items", []):
            total += 1
            if item.get("done"):
                done += 1
    return done, total
