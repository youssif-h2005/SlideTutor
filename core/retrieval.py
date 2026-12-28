"""Query handling for retrieval.

The lecture index is English: the embeddings come from an English model
(BAAI/bge-small-en-v1.5) and the keyword half of the hybrid score uses an
English TF-IDF vocabulary. An Arabic question therefore has to be turned
into English search phrases before it can find the right slides.

This module holds the parts that need neither Streamlit nor a model:
detecting Arabic, building the expansion prompt, parsing the model's reply,
and merging the results of several searches. Everything is a pure function,
so it can be tested on its own (tests/test_retrieval.py).
"""

import re

from core import generate

# Arabic block, Arabic Supplement and Arabic Extended-A. Covers the Arabic
# used in Egypt as well as Persian and Urdu letters.
_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")

MAX_VARIANTS = 3
MAX_VARIANT_CHARS = 160


def has_arabic(text):
    """True when the text contains Arabic-script characters."""

    return bool(_ARABIC_RE.search(text or ""))


def build_expansion_prompt(question):
    """Prompt asking a model for English search phrases for a question."""

    return f"""You help a search engine that indexes English lecture slides.

The student asked this question (it may be in Arabic):
{question}

Write {MAX_VARIANTS} short English search phrases that would find the slides
answering it.

Rules:
1. Keep the technical terms in English, as the slides write them (for
   example "confusion matrix", "batch normalization", "k-means").
2. One phrase per item, 2 to 8 words, no full sentences, no question marks.
3. Every phrase looks for the same thing, worded differently, so that a
   few searches together cover the question.
4. Never answer the question and never add a topic the student did not ask
   about.

Return ONLY a JSON object:

{{"queries": ["...", "...", "..."]}}"""


def parse_variants(reply, question):
    """English search phrases from a model reply, cleaned and capped."""

    data = generate.parse_json_loose(reply)
    raw = data.get("queries") if isinstance(data, dict) else None

    if not isinstance(raw, list):
        return []

    seen = {" ".join((question or "").lower().split())}
    variants = []

    for item in raw:
        if not isinstance(item, str):
            continue

        phrase = " ".join(item.split())

        if not phrase or len(phrase) > MAX_VARIANT_CHARS:
            continue

        # The index is English: an Arabic phrase cannot match anything.
        if has_arabic(phrase):
            continue

        key = phrase.lower()

        if key in seen:
            continue

        seen.add(key)
        variants.append(phrase)

        if len(variants) >= MAX_VARIANTS:
            break

    return variants


def search_queries(question, variants=None):
    """The queries to run, the student's own wording first."""

    queries = []
    seen = set()

    for item in [question] + list(variants or []):
        key = " ".join((item or "").lower().split())

        if not key or key in seen:
            continue

        seen.add(key)
        queries.append(item)

    return queries


def merge_hits(result_lists, top_k=5):
    """One ranked list from several searches, best score per slide."""

    best = {}

    for results in result_lists:
        for chunk in results or []:
            previous = best.get(chunk["id"])
            score = chunk.get("score", 0.0)

            if previous is None or score > previous.get("score", 0.0):
                best[chunk["id"]] = chunk

    ranked = sorted(
        best.values(),
        key=lambda chunk: chunk.get("score", 0.0),
        reverse=True,
    )

    return ranked[:top_k]
