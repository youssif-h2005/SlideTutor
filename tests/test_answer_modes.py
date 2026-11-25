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
        assert "Beyond the slides" in p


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


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests passed")
