"""Answer-from mode prompts: sections always present, web unavailability
is stated, and no-mode mixing.

Run: python tests/test_answer_modes.py   (no external test framework needed)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import generate
from core.web_search import build_web_prompt

CHUNKS = [
    {"lecture": "AI Introduction", "page": 5,
     "text": "Pattern recognition finds regularities in data."},
]
WEB = [
    {"domain": "example.com",
     "content": "Pattern recognition is a branch of machine learning. "
                "See https://example.com/pr"},
]


def test_combined_prompt_always_three_sections():
    for web in (WEB, []):
        p = generate.build_combined_prompt(
            "what is pattern recognition", CHUNKS, web)
        assert "From your slides" in p
        assert "From the web" in p
        assert "From AI knowledge" in p


def test_combined_prompt_marks_web_unavailable():
    p = generate.build_combined_prompt("q", CHUNKS, [])
    assert "(unavailable - no web results were provided)" in p
    assert "web search is unavailable right now" in p


def test_combined_prompt_with_web_includes_results():
    p = generate.build_combined_prompt("q", CHUNKS, WEB)
    web_section = p.split("WEB RESULTS:")[1]
    assert "example.com" in web_section
    assert not web_section.strip().startswith("(unavailable")


def test_combined_prompt_without_chunks_says_slides_miss():
    p = generate.build_combined_prompt("q", [], WEB)
    assert "slides don't cover it" in p or "From your slides" in p


def test_web_prompt_marks_web_unavailable():
    p = build_web_prompt("q", CHUNKS, [])
    assert "(unavailable - no web results were provided)" in p
    assert "web search is unavailable right now" in p


def test_web_prompt_two_labeled_parts():
    p = build_web_prompt("q", CHUNKS, WEB)
    assert "From your slides" in p
    assert "From the web" in p
    assert "example.com" in p



    print(f"{len(fns)} tests passed")


def test_combined_prompt_ai_section_has_depth_rules():
    p = generate.build_combined_prompt("q", CHUNKS, WEB)
    assert "From AI knowledge" in p
    assert "4-8 lines" in p
    assert "example" in p


def test_ai_prompt_full_explanation_structure():
    p = generate.build_ai_prompt("what is overfitting")
    assert "definition" in p and "intuition" in p and "example" in p
    assert "200-400 words" in p


def test_fix_math_collapses_duplicated_letter():
    assert generate.fix_math("a $d$d-dimensional space") == \
        "a $d$-dimensional space"
    assert generate.fix_math("a d $d$-dimensional space") == \
        "a $d$-dimensional space"


def test_fix_math_keeps_real_math():
    assert generate.fix_math("formula $x$x^2 = 5") == "formula $x$x^2 = 5"
    assert generate.fix_math("no math here") == "no math here"


def test_verify_citations_keeps_correct():
    ans = "The system has four stages [AI Introduction p.27]."
    cleaned, dropped = generate.verify_citations(ans, [
        {"lecture": "AI Introduction", "page": 27, "text": "x"}])
    assert cleaned == ans and dropped == []


def test_verify_citations_keeps_shortened_lecture_name():
    # The model often shortens a long lecture name to its first words.
    ans = "The definition [Lecture 1 p.4] says so."
    cleaned, dropped = generate.verify_citations(ans, [
        {"lecture": "Lecture 1 - Introduction to AI", "page": 4, "text": "x"}])
    assert cleaned == ans and dropped == []


def test_verify_citations_drops_name_that_matches_no_lecture():
    # A page number that exists somewhere is not proof for a lecture the
    # model invented: the citation names no retrieved lecture.
    ans = "The definition [L 1 p.4] says so."
    cleaned, dropped = generate.verify_citations(ans, [
        {"lecture": "AI Introduction", "page": 4, "text": "x"}])
    assert dropped == ["L 1 p.4"]
    assert "[L 1 p.4]" not in cleaned


def test_verify_citations_does_not_lend_lecture_10_pages_to_lecture_1():
    ans = "Claim [Lecture 1 p.9]."
    cleaned, dropped = generate.verify_citations(ans, [
        {"lecture": "Lecture 1", "page": 3, "text": "x"},
        {"lecture": "Lecture 10", "page": 9, "text": "y"}])
    assert dropped == ["Lecture 1 p.9"] and "[Lecture 1 p.9]" not in cleaned


def test_verify_citations_drops_invented_page():
    ans = "Claim [AI Introduction p.99] and ok claim [AI Introduction p.5]."
    cleaned, dropped = generate.verify_citations(ans, [
        {"lecture": "AI Introduction", "page": 5, "text": "x"}])
    assert dropped == ["AI Introduction p.99"]
    assert "[AI Introduction p.99]" not in cleaned
    assert "[AI Introduction p.5]" in cleaned


def test_verify_citations_no_chunks():
    ans = "Claim [AI Introduction p.5]."
    cleaned, dropped = generate.verify_citations(ans, [])
    assert cleaned == ans and dropped == []


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
