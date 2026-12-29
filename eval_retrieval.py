"""Retrieval evaluation: does the search put the right slide on top?

Two modes:

    python eval_retrieval.py --mode tfidf     # seconds, no model download
    python eval_retrieval.py --mode full      # dense + reranker: the real number

Two corpora:

    --corpus course   the labelled course questions in tests/retrieval_eval.json,
                      scored against pages.json (the course material, which is
                      NOT in this repo, so this corpus only runs on a machine
                      that has it)
    --corpus sample   the sample lecture committed in data/ (12 real slides,
                      CC BY 4.0) scored against tests/retrieval_eval_sample.json
    --corpus auto     course when pages.json is here, sample otherwise (default)

The labels are (lecture, page) pairs: the answer to the question is on that
page. The questions are paraphrased rather than copied from the slides, so
matching a few shared words is not enough.

Both modes call core.library.search, the function the app's hybrid search
uses, so the number measures the production retrieval path. `tfidf` runs the
keyword half only (alpha = 0); `full` adds the dense embeddings and the
cross-encoder reranker.

CI runs the sample corpus with a floor, so a change that breaks retrieval
fails the build. Before this, the CI step ran the course corpus, found no
pages.json, printed "Skipping" and exited 0: a gate that could never fail.
--require-corpus makes a missing corpus an error instead of a silent pass.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import library  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
PAGES_JSON = BASE_DIR / "pages.json"
LABELS_JSON = BASE_DIR / "tests" / "retrieval_eval.json"
SAMPLE_PDF = BASE_DIR / "data" / "Sample Lecture" / "Pattern Recognition Sample.pdf"
SAMPLE_LABELS = BASE_DIR / "tests" / "retrieval_eval_sample.json"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
ALPHA = 0.5
TOP_K = 3


def load_course_pages():
    with open(PAGES_JSON, encoding="utf-8") as f:
        return json.load(f)


def load_sample_pages():
    """The sample lecture, split into the same page chunks the app indexes."""

    texts = library.extract_pages(SAMPLE_PDF.read_bytes())
    lecture = SAMPLE_PDF.stem

    pages = []

    for number, text in enumerate(texts, start=1):

        text = library._fix_spaced_letters(text)

        if text:
            pages.append({
                "id": f"sample_p{number}",
                "lecture": lecture,
                "page": number,
                "source": SAMPLE_PDF.name,
                "text": text,
            })

    return pages


def load_labels(path, pages):
    with open(path, encoding="utf-8") as f:
        labels = json.load(f)

    known = {(p["lecture"], p["page"]) for p in pages}
    unknown = [
        item for item in labels
        if (item["lecture"], item["page"]) not in known
    ]

    if unknown:
        raise SystemExit(
            f"{path.name}: labels that do not exist in the corpus: "
            + ", ".join(f"{i['lecture']} p{i['page']}" for i in unknown)
        )

    return labels


def corpus_pages_and_labels(corpus):
    if corpus == "course":
        pages = load_course_pages()
        return pages, load_labels(LABELS_JSON, pages)

    pages = load_sample_pages()
    return pages, load_labels(SAMPLE_LABELS, pages)


def build_index(pages, dense=None):
    """The same index shape core.library.search expects."""

    docs = [p["text"] for p in pages]
    tfidf = TfidfVectorizer(lowercase=True, stop_words="english")

    try:
        sparse = tfidf.fit_transform(docs)
    except ValueError:
        tfidf, sparse = None, None

    if dense is None:
        dense = np.zeros((len(pages), 1), dtype=np.float32)

    return {
        "slug": "eval",
        "name": "eval",
        "chunks": pages,
        "dense": dense,
        "tfidf": tfidf,
        "sparse": sparse,
    }


def run(mode, pages, labels):
    index = build_index(pages)
    alpha = 0.0
    reranker = None
    dense_model = None

    if mode == "full":
        from sentence_transformers import CrossEncoder, SentenceTransformer

        dense_model = SentenceTransformer(MODEL_NAME)
        reranker = CrossEncoder(RERANKER_NAME)
        dense = dense_model.encode(
            [p["text"] for p in pages],
            normalize_embeddings=True,
            batch_size=32,
        )
        index = build_index(pages, dense=dense)
        alpha = ALPHA

    hits_at_1 = 0
    hits_at_3 = 0
    misses = []

    for item in labels:
        question = item["question"]

        if dense_model is not None:
            query_dense = dense_model.encode(
                [question], normalize_embeddings=True
            )[0]
        else:
            query_dense = np.zeros(index["dense"].shape[1], dtype=np.float32)

        found = library.search(
            index,
            question,
            query_dense,
            alpha=alpha,
            top_k=TOP_K,
            reranker=reranker,
        )

        keys = [(c["lecture"], c["page"]) for c in found]
        wanted = (item["lecture"], item["page"])

        if keys and keys[0] == wanted:
            hits_at_1 += 1

        if wanted in keys:
            hits_at_3 += 1
        else:
            misses.append((question, wanted, keys))

    return hits_at_1, hits_at_3, misses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["tfidf", "full"], default="tfidf")
    parser.add_argument(
        "--corpus",
        choices=["auto", "course", "sample"],
        default="auto",
        help="which labelled set to score (auto: course when pages.json exists)",
    )
    parser.add_argument(
        "--floor",
        type=float,
        default=0.0,
        help="minimum Hit@3 rate (0-1); exit 1 when the run scores below it",
    )
    parser.add_argument(
        "--require-corpus",
        action="store_true",
        help="fail (exit 2) when the chosen corpus is missing instead of skipping",
    )
    parser.add_argument(
        "--show-misses", action="store_true", help="print every question that missed"
    )
    args = parser.parse_args()

    corpus = args.corpus

    if corpus == "auto":
        corpus = "course" if PAGES_JSON.exists() else "sample"

    missing = {
        "course": not PAGES_JSON.exists(),
        "sample": not SAMPLE_PDF.exists(),
    }[corpus]

    if missing:
        what = "pages.json" if corpus == "course" else str(SAMPLE_PDF.relative_to(BASE_DIR))
        if args.require_corpus:
            print(f"The {corpus} corpus is not in this checkout ({what}).")
            raise SystemExit(2)
        print(
            f"The {corpus} corpus is not in this checkout ({what}), so the "
            "retrieval eval has nothing to search. Skipping."
        )
        return

    pages, labels = corpus_pages_and_labels(corpus)

    hits_at_1, hits_at_3, misses = run(args.mode, pages, labels)

    total = len(labels)
    rate_1 = hits_at_1 / total
    rate_3 = hits_at_3 / total

    print(f"corpus: {corpus}")
    print(f"mode: {args.mode}")
    print(f"questions: {total}, slides indexed: {len(pages)}")
    print(f"Hit@1: {hits_at_1}/{total} = {rate_1:.0%}")
    print(f"Hit@{TOP_K}: {hits_at_3}/{total} = {rate_3:.0%}")

    if args.show_misses:
        for question, wanted, got in misses:
            print(f"\nMISS  {question}")
            print(f"  wanted {wanted[0]} p{wanted[1]}")
            print(f"  got    {', '.join(f'{l} p{p}' for l, p in got) or '(nothing)'}")

    if rate_3 < args.floor:
        print(f"\nHit@{TOP_K} {rate_3:.0%} is below the floor of {args.floor:.0%}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
