"""Tests for the defects the read-only audit found on 29 December 2026.

Each test names the defect it locks down. Page-level behaviour (a checkbox
that opens unticked, a card that says the subject is gone) is checked in the
app itself; what is here is the logic behind it, plus a wiring check that the
app really calls that logic.
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from core import generate, library, planner, recording, sources, ui_html
from core import subject_state
from core.web_search import _content_words, _relevant

APP_SOURCE = (Path(__file__).resolve().parent.parent / "app.py").read_text(
    encoding="utf-8"
)


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        raise SystemExit(1)


# ---------------------------------------------------------------------
# 1) Math inside math delimiters was re-wrapped and printed as raw LaTeX
# ---------------------------------------------------------------------
def test_fix_math_leaves_math_inside_math_alone():
    vector = "The vector $x = (x_1,\\dots,x_d)$ is a point."
    check("vector stays one formula", generate.fix_math(vector) == vector)

    display = "$$ y = (a, \\alpha) $$"
    check("display math untouched", generate.fix_math(display) == display)

    # The same LaTeX group outside math is still wrapped.
    check(
        "bare latex group wrapped",
        generate.fix_math("the point (x_1, \\dots, x_d) here")
        == "the point $(x_1, \\dots, x_d)$ here",
    )

    # A wrapped \[...\] group becomes $$...$$ and is not re-wrapped after.
    converted = generate.fix_math("\\[ x = (a_1, \\dots, a_d) \\]")
    check("converted display math not re-wrapped", converted.count("$(") == 0)


# ---------------------------------------------------------------------
# 2) Sources matched single words and showed unrelated pages
# ---------------------------------------------------------------------
def test_sources_match_topics_and_check_relevance():
    check(
        "confusion matrix is machine learning",
        sources.detect_category("what is a confusion matrix in classification")
        == "ذكاء اصطناعي",
    )
    check(
        "vandermonde matrix is maths",
        sources.detect_category("vandermonde matrix determinant")
        == "رياضيات",
    )
    check(
        "plain matrix still maths",
        sources.detect_category("matrix") == "رياضيات",
    )
    check(
        "for loop still code",
        sources.detect_category("python for loop") == "برمجة",
    )

    results = [
        {
            "url": "https://mathworld.wolfram.com/VandermondeMatrix.html",
            "title": "Vandermonde Matrix",
            "content": "A Vandermonde matrix holds powers of numbers in each row.",
        },
        {
            "url": "https://www.khanacademy.org/optics",
            "title": "Circle of confusion",
            "content": "The circle of confusion explains depth of field in photography.",
        },
        {
            "url": "https://scikit-learn.org/confusion",
            "title": "Confusion matrix - scikit-learn",
            "content": "A confusion matrix shows true and predicted labels "
                       "for a classification model.",
        },
    ]

    kept = sources.clean_results(
        results,
        sources.ALL_DOMAINS,
        max_results=5,
        query="what is a confusion matrix in classification",
    )

    check(
        "relevance drops the unrelated pages",
        [item["title"] for item in kept] == ["Confusion matrix - scikit-learn"],
    )

    # No query means no relevance filter: the old call shape still works.
    check(
        "no query keeps the old behaviour",
        len(sources.clean_results(results, sources.ALL_DOMAINS, 5)) == 3,
    )


# ---------------------------------------------------------------------
# 3) Adding a script or notes deleted the recording's transcript
# ---------------------------------------------------------------------
def test_add_recording_keeps_transcript_script_and_notes():
    def encode(texts):
        return np.asarray(
            [[1.0, 0.0, 0.0, 0.0] for _ in texts], dtype=np.float32
        )

    before = library.DATA_DIR

    try:
        with tempfile.TemporaryDirectory() as tmp:
            library.DATA_DIR = Path(tmp)
            slug = library.create_subject("Recording Test")

            segments = [
                {"start": 0, "text": "a" * 500},
                {"start": 61, "text": "b" * 500},
            ]
            transcript = recording.transcript_chunks(
                segments, "L1", "rec.m4a", "rec"
            )
            library.add_recording(slug, "rec.m4a", "L1", transcript, encode)

            script_text = "\n\n".join(f"p{i} " + "x" * 400 for i in range(3))
            script = recording.text_chunks(
                script_text, "L1", "rec.m4a", "rec", "script"
            )
            library.add_recording(slug, "rec.m4a", "L1", script, encode)

            notes_text = "\n\n".join(f"n{i} " + "y" * 400 for i in range(3))
            notes = recording.text_chunks(
                notes_text, "L1", "rec.m4a", "rec", "notes"
            )
            library.add_recording(slug, "rec.m4a", "L1", notes, encode)

            kinds = [
                library._chunk_kind(c)
                for c in library.load_index(slug)["chunks"]
            ]

            check(
                "transcript survives the script and the notes",
                "transcript" in kinds,
            )
            check("script indexed", "script" in kinds)
            check("notes indexed", "notes" in kinds)

            meta = json.loads(
                (Path(tmp) / slug / "meta.json").read_text(encoding="utf-8")
            )
            check(
                "file entry counts all three",
                meta["files"]["rec.m4a"]["kept"] == len(kinds),
            )

            # Re-running one step still replaces only that step.
            library.add_recording(slug, "rec.m4a", "L1", transcript, encode)
            kinds_again = [
                library._chunk_kind(c)
                for c in library.load_index(slug)["chunks"]
            ]
            check(
                "re-transcribing does not duplicate",
                sorted(kinds_again) == sorted(kinds),
            )
    finally:
        library.DATA_DIR = before


# ---------------------------------------------------------------------
# 4) An Arabic question produced no content words, so every result was
#    filtered out in the web modes
# ---------------------------------------------------------------------
def test_arabic_questions_survive_the_relevance_filter():
    words = _content_words("اشرح لي الشبكات العصبية")
    check("arabic content words kept", len(words) >= 2)

    check("latin words still work", _content_words("neural network") == ["neural", "network"])

    check(
        "nothing to filter on means no filtering",
        _relevant({"title": "x", "content": "y"}, []),
    )

    check(
        "arabic result matches the arabic question",
        _relevant(
            {
                "title": "الشبكات العصبية",
                "content": "الشبكة العصبية تتعلم من البيانات",
            },
            words,
        ),
    )


# ---------------------------------------------------------------------
# 5) Citation verification was looser than it claimed
# ---------------------------------------------------------------------
def test_verify_citations_is_strict():
    chunks = [
        {"lecture": "Lecture 1", "page": 3, "text": "x"},
        {"lecture": "Lecture 10", "page": 9, "text": "y"},
    ]

    cleaned, dropped = generate.verify_citations(
        "Claim [Lecture 1 p.9].", chunks
    )
    check(
        "Lecture 1 does not borrow Lecture 10's page",
        dropped == ["Lecture 1 p.9"],
    )

    cleaned, dropped = generate.verify_citations(
        "Claim [Week 3 p.9].", chunks
    )
    check(
        "a page that exists somewhere is not proof",
        dropped == ["Week 3 p.9"],
    )

    cleaned, dropped = generate.verify_citations(
        "Claim [Lecture 10 p.9].", chunks
    )
    check("the right lecture and page is kept", cleaned == "Claim [Lecture 10 p.9]." and not dropped)


# ---------------------------------------------------------------------
# 6) Session state leaked across subjects
# ---------------------------------------------------------------------
def test_subject_reset_covers_every_subject_scoped_key():
    keys = subject_state.SUBJECT_RESET_KEYS

    for name in (
        "exam", "exam_result",                       # exam mode
        "scan_pages", "scan_name",                   # scanned page
        "rec_last",                                  # last recording
        "sources_links", "sources_category",         # sources
        "view_slide",                                # slide viewer
        "dash_advice", "dash_round",                 # dashboard advice
        "rv_result", "rv_card", "rv_round",          # review
        "conv_turns", "conv_id",                     # conversation
        "tutor_log", "tutor_question",               # tutor
        "quiz", "flashcards", "question", "answer",  # the old set
    ):
        check(f"reset covers {name}", name in keys)

    state = {"exam": {"q": 1}, "quiz": [1, 2], "active_subject": "s1"}
    subject_state.reset_subject_state(state)

    check("exam cleared", state["exam"] is None)
    check("quiz cleared", state["quiz"] == [])
    check("unrelated keys untouched", state["active_subject"] == "s1")

    # The reset hands out copies, so mutating one subject's list cannot leak
    # into the next reset.
    state["quiz"].append("leak")
    check("template not mutated", subject_state.SUBJECT_RESET_KEYS["quiz"] == [])

    check(
        "app wires the reset",
        "reset_subject_state(st.session_state)" in APP_SOURCE,
    )


# ---------------------------------------------------------------------
# 7) "1 2 3" was collapsed to "123" at index time
# ---------------------------------------------------------------------
def test_spaced_letters_are_letters_only():
    check(
        "numbers keep their spaces",
        library._fix_spaced_letters("1 2 3") == "1 2 3",
    )
    check(
        "a spaced word is joined",
        library._fix_spaced_letters("Q U A N T I Z E D data")
        == "QUANTIZED data",
    )
    check(
        "short lower case run untouched",
        library._fix_spaced_letters("a b c") == "a b c",
    )


# ---------------------------------------------------------------------
# 8) My Library raised StopIteration when the subject disappeared
# ---------------------------------------------------------------------
def test_find_subject_returns_none_instead_of_raising():
    before = library.DATA_DIR

    try:
        with tempfile.TemporaryDirectory() as tmp:
            library.DATA_DIR = Path(tmp)
            library.create_subject("Kept")

            check("existing subject found", library.find_subject("kept") is not None)
            check("missing subject is None", library.find_subject("gone") is None)
    finally:
        library.DATA_DIR = before

    check(
        "My Library uses the safe lookup",
        "library.find_subject(slug)" in APP_SOURCE,
    )
    check(
        "no bare next() left in the app",
        "next(" not in APP_SOURCE,
    )


# ---------------------------------------------------------------------
# 9) Planner checkboxes kept the old plan's ticks
# ---------------------------------------------------------------------
def test_plan_fingerprint_changes_when_a_plan_is_rebuilt():
    import datetime as dt

    today = dt.date(2026, 12, 10)
    exam = dt.date(2026, 12, 20)

    first = planner.build_plan(["L1", "L2", "L3"], exam, today=today)
    same = planner.build_plan(["L1", "L2", "L3"], exam, today=today)
    changed = planner.build_plan(["L1", "L2", "L4"], exam, today=today)

    check(
        "the same plan keeps its keys",
        planner.plan_fingerprint(first) == planner.plan_fingerprint(same),
    )
    check(
        "a rebuilt plan gets fresh keys",
        planner.plan_fingerprint(first) != planner.plan_fingerprint(changed),
    )
    check(
        "app keys the checkboxes by the plan",
        "plan_fingerprint(plan)" in APP_SOURCE,
    )


# ---------------------------------------------------------------------
# 10) Lecture names and model output went into HTML unescaped
# ---------------------------------------------------------------------
def test_html_is_escaped():
    nasty = "<img src=x onerror=alert(1)>"

    card = ui_html.task_card_html("Explain", ["From: " + nasty])
    check("task card escapes lines", nasty not in card and "&lt;img" in card)

    card = ui_html.task_card_html(nasty, ["ok"])
    check("task card escapes the title", nasty not in card)

    cite = ui_html.citation_html(nasty, 3, 0.5)
    check("citation escapes the lecture", nasty not in cite and "&lt;img" in cite)

    ref = ui_html.reference_html("<b>term</b>", nasty, " p.2")
    check("reference escapes both sides", "<b>term</b>" not in ref and nasty not in ref)

    info = ui_html.key_info_html(nasty)
    check("key info escapes the badge", nasty not in info)

    check(
        "app renders the cards through the escaping helpers",
        "ui_html.task_card_html(" in APP_SOURCE
        and "ui_html.citation_html(" in APP_SOURCE
        and "ui_html.reference_html(" in APP_SOURCE,
    )


# ---------------------------------------------------------------------
# 11) The brand said "AI Study Assistant"; the not-found card never showed
#     in Lectures + Web + AI
# ---------------------------------------------------------------------
def test_brand_and_not_found_card():
    brand = ui_html.brand_html(2, 20)
    check("brand says SlideTutor", "SlideTutor" in brand)
    check("old brand is gone", "Study Assistant" not in brand)

    missing = (
        "**From your slides**\n"
        "The slides do not cover this topic.\n\n"
        "**From the web**\n- something\n\n"
        "**From AI knowledge**\n- more\n"
    )
    check("a missing slides part is seen", generate.slides_part_missing(missing))

    present = (
        "**From your slides**\n"
        "Gradient descent steps downhill [L1 p.3].\n\n"
        "**From the web**\n- something\n\n"
        "**From AI knowledge**\n- more\n"
    )
    check(
        "a real slides part is not a miss",
        not generate.slides_part_missing(present),
    )

    plain = "I don't know based on the lectures."
    check("a plain answer has no slides part", generate.slides_part(plain) is None)

    check(
        "the app delegates the not-found check",
        "generate.slides_part_missing(answer)" in APP_SOURCE,
    )


test_fix_math_leaves_math_inside_math_alone()
test_sources_match_topics_and_check_relevance()
test_add_recording_keeps_transcript_script_and_notes()
test_arabic_questions_survive_the_relevance_filter()
test_verify_citations_is_strict()
test_subject_reset_covers_every_subject_scoped_key()
test_spaced_letters_are_letters_only()
test_find_subject_returns_none_instead_of_raising()
test_plan_fingerprint_changes_when_a_plan_is_rebuilt()
test_html_is_escaped()
test_brand_and_not_found_card()
print("all audit-fix tests passed")
