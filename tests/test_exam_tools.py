"""Tests for exam mode, planner, mind maps and slide previews.

Run directly: python tests/test_exam_tools.py
"""

import datetime as dt
import sys
import tempfile
from pathlib import Path

import numpy as np
from reportlab.pdfgen import canvas

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import exam, library, mindmap, planner, slides  # noqa: E402


def _fake_encode(texts):
    return np.array(
        [[len(t) % 7, len(t) % 13, 1.0, 0.5] for t in texts], dtype=np.float32
    )


def test_exam_parse_and_grading():
    raw = (
        'Here is your exam:\n```json\n{"mcq": ['
        '{"question": "2+2?", "choices": ["3", "4", "5", "6"], '
        '"answer": 1, "lecture": "Math"},'
        '{"question": "bad", "choices": ["x"], "answer": 9, "lecture": "Math"}'
        '], "short": [{"question": "Why?", "model_answer": "Because.", '
        '"lecture": "Math"}]}\n```'
    )
    data = exam.parse_exam(raw)
    assert len(data["mcq"]) == 1          # the broken question is dropped
    assert data["mcq"][0]["answer"] == 1
    assert len(data["short"]) == 1

    weak = exam.weak_topics(data, [False], [30])
    assert weak[0]["lecture"] == "Math"
    assert weak[0]["correct"] == 0 and weak[0]["total"] == 2

    strong = exam.weak_topics(data, [True], [80])
    assert strong[0]["pct"] == 100

    g = exam.parse_short_grade('{"score": 120, "feedback": "good"}')
    assert g["score"] == 100              # clamped
    assert exam.parse_short_grade("garbage")["score"] is None
    print("exam ok")


def test_planner():
    plan = planner.build_plan(
        ["L1", "L2", "L3", "L4", "L5"], "2026-12-20",
        today=dt.date(2026, 12, 15),
    )
    texts = [i["text"] for d in plan["days"] for i in d["items"]]
    for lec in ["L1", "L2", "L3", "L4", "L5"]:
        assert lec in texts                 # nothing left out
    assert plan["days"][-1]["date"] == "2026-12-19"   # exam day left free

    plan["days"][0]["items"][0]["done"] = True
    assert planner.plan_progress(plan) == (1, 7)

    try:
        planner.build_plan(["L1"], "2020-01-01", today=dt.date(2026, 1, 1))
        raise AssertionError("past date must fail")
    except ValueError:
        pass
    print("planner ok")


def test_mindmap():
    tree = mindmap.parse_mindmap(
        '{"title": "Root", "children": ['
        '{"title": "A", "children": [{"title": "A1"}, {"title": "A2"}]},'
        '{"title": "B"}]}'
    )
    assert tree["title"] == "Root"
    assert len(tree["children"]) == 2

    svg = mindmap.render_svg(tree)
    assert svg.startswith("<svg") and "</svg>" in svg
    for label in ("Root", "A", "A1", "A2", "B"):
        assert label in svg

    md = mindmap.to_markdown(tree)
    assert md.startswith("# Root") and "- A1" in md

    try:
        mindmap.parse_mindmap("not json")
        raise AssertionError("bad json must fail")
    except ValueError:
        pass
    print("mindmap ok")


def test_slides():
    with tempfile.TemporaryDirectory() as td:
        library.DATA_DIR = Path(td) / "subjects"
        preview = Path(td) / "previews"

        pdf = Path(td) / "lec.pdf"
        c = canvas.Canvas(str(pdf))
        c.drawString(72, 720, "Bayes theorem overview and examples.")
        c.showPage()
        c.drawString(72, 720, "Gradient descent update rule.")
        c.save()

        slug = library.create_subject("Preview Test")
        library.add_pdf(slug, "lec.pdf", pdf.read_bytes(), _fake_encode)

        png = slides.render_slide(slug, "lec.pdf", 2, preview_dir=preview)
        assert png.exists() and png.stat().st_size > 1000
        # second render is the cached file
        assert slides.render_slide(slug, "lec.pdf", 2, preview_dir=preview) == png

        try:
            slides.render_slide(slug, "lec.pdf", 99, preview_dir=preview)
            raise AssertionError("out of range must fail")
        except slides.SlideError:
            pass

        try:
            slides.render_slide(slug, "missing.pdf", 1, preview_dir=preview)
            raise AssertionError("missing pdf must fail")
        except slides.SlideError:
            pass

        # search results now carry the source file name
        res = library.search(
            library.load_index(slug), "gradient", _fake_encode(["gradient"])
        )
        assert res[0]["source"] == "lec.pdf"
    print("slides ok")


if __name__ == "__main__":
    test_exam_parse_and_grading()
    test_planner()
    test_mindmap()
    test_slides()
    print("all patch-10 tests passed")
