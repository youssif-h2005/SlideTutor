"""Tests for follow-up handling and saved chat history.

Run: python tests/test_chat.py   (no external test framework needed)
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import chat_store, generate


def test_followup_detection():
    turns = [{"q": "what is pattern recognition", "a": "It is the task of..."}]
    assert generate.is_followup("explain more", turns)
    assert generate.is_followup("فهمني أكتر", turns)
    assert generate.is_followup("give me an example please", turns)
    assert generate.is_followup("and in practice?", turns)
    assert not generate.is_followup("explain more", [])
    assert not generate.is_followup(
        "what is the difference between supervised and unsupervised learning",
        turns,
    )


def test_history_block():
    turns = [
        {"q": "q1", "a": "a1"},
        {"q": "q2", "a": "a2" * 2000},
    ]
    block = generate.build_history_block(turns)
    assert "q1" in block and "q2" in block
    assert "LAST question" in block
    assert len(block) < 1200  # answers are trimmed


def test_chat_store_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        chat_store.CONV_DIR = Path(td)
        cid = chat_store.save_conversation(
            "subj", None, [{"q": "hello", "a": "hi", "mode": "x", "ts": 1}]
        )
        assert cid
        convs = chat_store.list_conversations("subj")
        assert len(convs) == 1 and convs[0]["title"] == "hello"
        assert convs[0]["turns"] == 1
        conv = chat_store.load_conversation("subj", cid)
        assert conv["turns"][0]["q"] == "hello"
        created = conv["created"]

        # update keeps the id and created date, bumps the turn count
        cid2 = chat_store.save_conversation(
            "subj",
            cid,
            [
                {"q": "hello", "a": "hi"},
                {"q": "explain more", "a": "more detail"},
            ],
        )
        assert cid2 == cid
        conv = chat_store.load_conversation("subj", cid)
        assert conv["created"] == created and len(conv["turns"]) == 2

        chat_store.delete_conversation("subj", cid)
        assert chat_store.list_conversations("subj") == []
        assert chat_store.load_conversation("subj", cid) is None


def test_web_relevance_filter():
    from core.web_search import _relevant, _content_words

    words = _content_words("what is Bayes theorem")
    assert _relevant({"title": "Bayes' theorem", "content": "In probability theory, Bayes' theorem..."}, words)
    assert not _relevant({"title": "Song lyrics", "content": "baby baby oh yeah music video"}, words)


if __name__ == "__main__":
    test_followup_detection()
    test_history_block()
    test_chat_store_roundtrip()
    test_web_relevance_filter()
    print("all chat tests passed")
