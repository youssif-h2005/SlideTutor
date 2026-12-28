"""Bank evaluation: the RAG answers a labelled exam question bank.

The question bank, its answer key and the course page index are course material and
are deliberately not in this repository. Drop your own pages.json and
question_bank.json here to run it; without them the script exits cleanly.

Run with any provider key, for example:

    python eval_bank.py                      # Groq default (GROQ_API_KEY in .env)
    python eval_bank.py --provider "Google Gemini (free)" --model gemini-4-hydrogen

Prints correct / wrong / not-in-lectures and writes eval_results.json.
"""

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from core import generate, llm as llm_providers

BASE_DIR = Path(__file__).parent
PAGES_JSON = BASE_DIR / "pages.json"
BANK_JSON = BASE_DIR / "question_bank.json"
ANSWER_KEY_DOCX = BASE_DIR / "question_bank_answer_key.docx"
OLD_RESULTS = BASE_DIR / "bank_eval_results.json"
OUT_JSON = BASE_DIR / "eval_results.json"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load_answer_key():
    """bank id -> correct letters, from the answer-key docx (or old results)."""
    try:
        from docx import Document

        key = {}
        current = None
        for paragraph in Document(ANSWER_KEY_DOCX).paragraphs:
            text = paragraph.text.strip()
            m = re.match(r"^(\d+)\.\s*\[(.+?)\]", text)
            if m:
                current = f"bank_{m.group(1)}"
                continue
            m = re.match(r"^Answer:\s*(.+)$", text)
            if m and current is not None and current not in key:
                key[current] = [x.strip() for x in m.group(1).split(",")]
        if key:
            return key
    except Exception:
        pass

    # Fallback: reuse the keys stored in the previous evaluation
    return {r["id"]: r["key"] for r in json.load(open(OLD_RESULTS))}


def build_index():
    """The same hybrid index the app builds when you upload the PDFs."""
    pages = json.load(open(PAGES_JSON))
    docs = [p["text"] for p in pages]
    model = SentenceTransformer(MODEL_NAME)
    dense = model.encode(docs, normalize_embeddings=True, batch_size=32)
    tfidf = TfidfVectorizer(lowercase=True, stop_words="english")
    sparse = tfidf.fit_transform(docs)
    return pages, model, np.asarray(dense, dtype=np.float32), tfidf, sparse


def min_max(s):
    if s.max() == s.min():
        return np.zeros_like(s)
    return (s - s.min()) / (s.max() - s.min())


def hybrid_search(query, index, alpha=0.5, top_k=3, reranker=None):
    pages, model, dense, tfidf, sparse = index
    qd = model.encode([query], normalize_embeddings=True)[0]
    dense_scores = dense @ qd
    sparse_scores = (sparse @ tfidf.transform([query]).T).toarray().ravel()
    h = alpha * min_max(dense_scores) + (1 - alpha) * min_max(sparse_scores)
    pool = max(top_k, 10) if reranker is not None else top_k
    top = np.argsort(h)[::-1][:pool]
    if reranker is not None:
        scores = reranker.predict([(query, pages[i]["text"]) for i in top])
        top = [top[j] for j in np.argsort(scores)[::-1][:top_k]]
    return [pages[i] for i in top]


def build_bank_prompt(q, retrieved):
    slides = "\n\n---\n\n".join(
        f"[slide id: {c['id']}]\n{c['text']}" for c in retrieved
    )
    options = "\n".join(f"{k}. {v}" for k, v in q["options"].items())
    rule = (
        "Exactly ONE option is correct."
        if q["type"] == "single"
        else "One or MORE options are correct (select all that apply)."
    )
    return f"""You answer an exam question using ONLY the lecture slides below.

Slides:
{slides}

Question ({rule})
{q['question']}
{options}

Rules:
1. Use only the slides. Do not use outside knowledge.
2. If the slides do not contain enough information to answer, reply with "in_lectures": false and "answer": [].
3. Otherwise reply with "in_lectures": true, the correct letter(s), and the id of the slide you used.

Reply in JSON only, like this:
{{"in_lectures": true, "answer": ["B"], "source": "one of the slide ids above"}}"""


def main():
    missing = [q.name for q in (PAGES_JSON, BANK_JSON) if not q.exists()]
    if missing:
        print("Not in this checkout: " + ", ".join(missing) + ". This script needs a course page index and a labelled question bank; add your own to run it. Skipping.")
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="Groq (free)",
                    choices=list(llm_providers.PROVIDERS))
    ap.add_argument("--model", default=None)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--no-rerank", action="store_true")
    args = ap.parse_args()

    load_dotenv(BASE_DIR / ".env", override=True)

    info = llm_providers.PROVIDERS[args.provider]
    model_id = args.model or info["models"][0]
    key = os.getenv(info["key_name"])
    if not key:
        raise SystemExit(
            f"{info['key_name']} is missing. Put it in .env or the environment."
        )

    bank = json.load(open(BANK_JSON))
    answer_key = load_answer_key()
    eval_bank = [
        q for q in bank
        if q["id"] in answer_key
        and not (q["type"] == "single" and len(answer_key[q["id"]]) != 1)
        and not (q["type"] == "multiple" and len(answer_key[q["id"]]) < 2)
    ]
    print(f"Evaluating {len(eval_bank)} questions "
          f"with {args.provider} / {model_id}")

    index = build_index()
    reranker = None if args.no_rerank else CrossEncoder(RERANKER_NAME)
    llm = llm_providers.make_llm(args.provider, model_id, key, temperature=0)

    results = []
    for i, q in enumerate(eval_bank, start=1):
        query = q["question"] + " " + " ".join(q["options"].values())
        retrieved = hybrid_search(query, index, alpha=args.alpha,
                                  top_k=3, reranker=reranker)
        retrieved_ids = [c["id"] for c in retrieved]

        try:
            raw = llm.invoke(build_bank_prompt(q, retrieved)).content
            data = generate.parse_json_loose(raw) or {}
        except Exception as e:
            print(f"  {q['id']}: LLM error: {e}")
            data = {}

        in_lectures = data.get("in_lectures") is True
        answer = data.get("answer")
        if not isinstance(answer, list):
            answer = []
        source = data.get("source") or ""

        key_letters = answer_key[q["id"]]
        if not in_lectures or source not in retrieved_ids:
            status = "not in lectures"
        elif set(answer) == set(key_letters):
            status = "correct"
        else:
            status = "wrong"

        results.append({
            "id": q["id"], "section": q["section"], "type": q["type"],
            "question": q["question"], "key": key_letters,
            "predicted": answer, "source": source,
            "retrieved": retrieved_ids, "status": status,
        })
        print(f"  [{i}/{len(eval_bank)}] {q['id']}: {status}")

    n = len(results)
    correct = sum(1 for r in results if r["status"] == "correct")
    wrong = sum(1 for r in results if r["status"] == "wrong")
    absent = sum(1 for r in results if r["status"] == "not in lectures")

    print()
    print(f"Model: {args.provider} / {model_id} "
          f"(alpha={args.alpha}, rerank={'off' if args.no_rerank else 'on'})")
    print(f"Correct:          {correct}/{n} ({100*correct/n:.1f}%)")
    print(f"Wrong:            {wrong}/{n} ({100*wrong/n:.1f}%)")
    print(f"Not in lectures:  {absent}/{n} ({100*absent/n:.1f}%)")
    attempted = correct + wrong
    if attempted:
        print(f"Accuracy when attempted: {correct}/{attempted} "
              f"({100*correct/attempted:.1f}%)")
    print("Baseline (old pipeline): correct 58.9%, wrong 7.0%, "
          "not in lectures 34.1%, attempted accuracy 89.4%")

    json.dump(results, open(OUT_JSON, "w"), indent=1)
    print(f"Details saved to {OUT_JSON.name}")


if __name__ == "__main__":
    main()
