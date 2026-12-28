"""Tests for the tutor, recordings, scan, sources and progress modules.

These modules are pure Python (no Streamlit, no network), so they can run in
CI without API keys.
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from core import library, progress, recording, scan, sources, tutor


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        raise SystemExit(1)


# ---------------------------------------------------------------- tutor
def test_tutor():
    verdict, feedback = tutor.parse_grade("[GOOD] right, and the slide says so.")
    check("grade GOOD", verdict == "GOOD" and feedback.startswith("right"))

    verdict, _ = tutor.parse_grade("[weak] missed the point")
    check("grade lower case", verdict == "WEAK")

    verdict, _ = tutor.parse_grade("no tag at all")
    check("grade fallback", verdict == "PARTIAL")

    check("next advance on good", tutor.next_state("GOOD", 0) == "advance")
    check("next retry on weak", tutor.next_state("WEAK", 0) == "retry")
    check("next advance after max", tutor.next_state("WEAK", 2) == "advance")

    check("skip mark", tutor.is_skip("[SKIP]") and not tutor.is_skip("explain"))

    chunks = [
        {"lecture": "L1", "page": 1, "text": "short"},
        {"lecture": "L1", "page": 2, "text": "x" * 100},
        {"lecture": "L2", "page": 1, "text": "y" * 100},
    ]
    usable = tutor.usable_chunks({"chunks": chunks})
    check("usable chunks skip short", [c["page"] for c in usable] == [2, 1])
    check("usable chunks by lecture", len(tutor.usable_chunks({"chunks": chunks}, "L1")) == 1)

    prompt = tutor.lesson_prompt(chunks[1], "Write in English.")
    check("lesson prompt has slide text", "x" * 50 in prompt)
    check("lesson prompt keeps language rule", "Write in English." in prompt)

    grade = tutor.grade_prompt(chunks[1], "why?", "because", "Write in English.")
    check("grade prompt carries answer", "because" in grade)


# ------------------------------------------------------------- progress
def test_progress():
    with tempfile.TemporaryDirectory() as tmp:
        data = progress.load(tmp, "s1")
        check("progress empty", data == {"weak": [], "done": []})

        progress.add_weak(data, "L1", 3, "why?", "now")
        progress.add_weak(data, "L1", 3, "why again?", "later")
        check("weak counted once", len(data["weak"]) == 1 and data["weak"][0]["hits"] == 2)

        progress.mark_done(data, "L1", 3)
        check("done clears weak", not data["weak"] and data["done"] == ["L1|3"])

        Path(tmp, "s1").mkdir()
        progress.save(tmp, "s1", data)
        check("progress saved", json.loads(Path(tmp, "s1", progress.FILENAME).read_text())["done"] == ["L1|3"])

        check("load ignores junk", progress.load(tmp, "nope") == {"weak": [], "done": []})

        index = {"chunks": [
            {"lecture": "L1", "page": 3, "text": "a" * 100},
            {"lecture": "L1", "page": 4, "text": "b" * 100},
        ]}
        weak = {"weak": [{"lecture": "L1", "page": 3}], "done": []}
        check("weak chunks", [c["page"] for c in progress.weak_chunks(index, weak)] == [3])


# ------------------------------------------------------------ recording
def test_recording():
    check("audio ext", recording.is_audio("lecture.M4A") and not recording.is_audio("a.pdf"))
    check("minute label", recording.minute_label(125) == "2:05")

    segments = [{"start": 0, "text": "a" * 500}, {"start": 61, "text": "b" * 500}]
    blocks = recording.chunk_segments(segments, chunk_chars=400)
    check("chunks split", len(blocks) == 2 and blocks[1]["start"] == 61)

    chunks = recording.transcript_chunks(segments, "L1", "rec.m4a", "rec")
    check("transcript chunk shape", chunks[0]["lecture"] == "L1" and "دقيقة" in chunks[0]["text"])

    notes = "\n\n".join("part %d %s" % (n, "x" * 400) for n in range(4))
    note_chunks = recording.text_chunks(notes, "L1", "rec.m4a", "rec", "notes")
    check("notes chunked", len(note_chunks) == 2 and note_chunks[0]["page"] == 1)

    parts = recording.split_for_llm("Sentence one. " * 1000, size=1000)
    check("split for llm", len(parts) > 1 and all(len(p) <= 1000 for p in parts))

    try:
        recording.transcribe(b"x", "a.mp3", "")
        check("transcribe needs key", False)
    except recording.RecordingError:
        check("transcribe needs key", True)


# ---------------------------------------------------------------- scan
def test_scan():
    check("is pdf by name", scan.is_pdf("page.PDF", b""))
    check("is pdf by magic", scan.is_pdf("page", b"%PDF-1.7"))
    check("clean fence", scan.clean_page_text("```markdown\nhello\n```") == "hello")

    chunks = scan.pages_to_chunks(["short", "a" * 40], "L1", "page.pdf", "page")
    check("scan chunks drop empty", len(chunks) == 1 and chunks[0]["page"] == 2)


# ------------------------------------------------------------- sources
def test_sources():
    check("category ai", sources.detect_category("neural network training") == "ذكاء اصطناعي")
    check("category code", sources.detect_category("python for loop") == "برمجة")
    check("category fallback", sources.detect_category("random words here") == "عام")

    check("trusted host", sources.is_trusted("https://www.w3schools.com/python"))
    check("untrusted host", not sources.is_trusted("https://spam.example/x"))
    check("subdomain trusted", sources.is_trusted("https://pandas.pydata.org/docs"))

    results = [
        {"url": "https://w3schools.com/a", "title": "A", "content": "one"},
        {"url": "https://w3schools.com/b", "title": "B", "content": "two"},
        {"url": "https://spam.example/x", "title": "S", "content": "no"},
    ]
    cleaned = sources.clean_results(results, sources.domains_for("برمجة"))
    check("clean keeps trusted once", len(cleaned) == 1 and cleaned[0]["domain"] == "w3schools.com")

    empty = sources.study_links("")
    check("study_links empty topic", empty["error"] == "Empty topic.")


# ------------------------------------------------------------- library
def test_add_recording():
    def encode(texts):
        out = []
        for text in texts:
            vec = np.zeros(8, dtype=np.float32)
            for word in text.lower().split():
                vec[hash(word) % 8] += 1.0
            out.append(vec)
        return np.asarray(out, dtype=np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        library.DATA_DIR = Path(tmp)
        slug = library.create_subject("Recording Test")

        chunks = [
            {"id": "r_t0", "lecture": "L1", "page": 0, "source": "r.m4a",
             "text": "[L1 · دقيقة 0:00]\ngradient descent moves downhill"},
        ]
        result = library.add_recording(slug, "r.m4a", "L1", chunks, encode)
        check("add_recording kept", result["kept"] == 1)

        index = library.load_index(slug)
        check("recording indexed", len(index["chunks"]) == 1)
        meta = json.loads((Path(tmp) / slug / "meta.json").read_text(encoding="utf-8"))
        check("recording listed", meta["files"]["r.m4a"]["kind"] == "recording")

        # Re-adding the same file replaces its chunks instead of duplicating.
        library.add_recording(slug, "r.m4a", "L1", chunks, encode)
        check("recording replaces", len(library.load_index(slug)["chunks"]) == 1)

        hits = library.search(index, "gradient descent", encode(["gradient descent"])[0])
        check("recording searchable", hits and hits[0]["id"] == "r_t0")


test_tutor()
test_progress()
test_recording()
test_scan()
test_sources()
test_add_recording()
print("all new-feature tests passed")
