"""Arabic query expansion and result merging (core/retrieval.py).

No model and no Streamlit: everything here is a pure function.

Run: python tests/test_retrieval.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import retrieval


def test_has_arabic():
    assert retrieval.has_arabic("ايه هي الـ confusion matrix")
    assert retrieval.has_arabic("اشرحلي k-means")
    assert not retrieval.has_arabic("what is k-means")
    assert not retrieval.has_arabic("")
    assert not retrieval.has_arabic(None)


def test_parse_variants_plain_json():
    reply = (
        '{"queries": ["confusion matrix explained", '
        '"precision and recall formulas"]}'
    )
    assert retrieval.parse_variants(reply, "ايه هي الـ confusion matrix") == [
        "confusion matrix explained",
        "precision and recall formulas",
    ]


def test_parse_variants_fenced_json():
    reply = (
        '```json\n{"queries": ["k-means clustering steps"]}\n```'
    )
    assert retrieval.parse_variants(reply, "اشرح k-means") == [
        "k-means clustering steps",
    ]


def test_parse_variants_drops_arabic_and_duplicates():
    reply = (
        '{"queries": ["شرح الـ k-means", "k-means clustering steps", '
        '"K-Means Clustering Steps", "k-means clustering steps"]}'
    )
    assert retrieval.parse_variants(reply, "اشرح k-means") == [
        "k-means clustering steps",
    ]


def test_parse_variants_caps_and_cleans():
    reply = (
        '{"queries": ["a b", "  c   d  ", "e f", "g h", "i j"]}'
    )
    got = retrieval.parse_variants(reply, "سؤال")
    assert got == ["a b", "c d", "e f"]
    assert len(got) == retrieval.MAX_VARIANTS


def test_parse_variants_junk_returns_empty():
    assert retrieval.parse_variants("", "سؤال") == []
    assert retrieval.parse_variants("no json here", "سؤال") == []
    assert retrieval.parse_variants('{"queries": "one phrase"}', "سؤال") == []
    assert retrieval.parse_variants('{"queries": [1, 2]}', "سؤال") == []


def test_search_queries_keeps_original_first_and_dedupes():
    got = retrieval.search_queries(
        "اشرح k-means",
        ["k-means clustering steps", "اشرح k-means", "  ", "K-Means Clustering Steps"],
    )
    assert got == ["اشرح k-means", "k-means clustering steps"]


def test_merge_hits_keeps_best_score():
    a = {"id": "x", "score": 0.2, "text": "from query one"}
    b = {"id": "x", "score": 0.9, "text": "from query two"}
    c = {"id": "y", "score": 0.5, "text": "other slide"}
    merged = retrieval.merge_hits([[a], [b, c]], top_k=5)
    assert [m["id"] for m in merged] == ["x", "y"]
    assert merged[0]["text"] == "from query two"


def test_merge_hits_sorts_and_truncates():
    lists = [
        [
            {"id": "low", "score": 0.1},
            {"id": "high", "score": 0.8},
            {"id": "mid", "score": 0.4},
        ]
    ]
    merged = retrieval.merge_hits(lists, top_k=2)
    assert [m["id"] for m in merged] == ["high", "mid"]


def test_merge_hits_handles_empty():
    assert retrieval.merge_hits([], top_k=3) == []
    assert retrieval.merge_hits([[], None], top_k=3) == []


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
