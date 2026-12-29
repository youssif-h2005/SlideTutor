"""Personal library for the Study Assistant.

A student creates subjects and uploads PDFs into them. Everything is stored
on disk, so it is still there the next time the app starts.

    user_data/subjects/<slug>/
        meta.json         subject name + the list of uploaded files
        chunks.json       one entry per slide/page: id, lecture, page, source, text
        embeddings.npy    one row per chunk (same order as chunks.json)
        files/            the original PDFs

This module does not import Streamlit, so it can be tested on its own
(see test_library.py). Later, the storage functions can be pointed at a
cloud database without touching the rest of the app.
"""

import hashlib
import io
import json
import re
import shutil
import time
from pathlib import Path

import numpy as np
from pypdf import PdfReader
from core import context
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "user_data" / "subjects"   # default, when no visitor is set

MIN_CHARS = 30            # pages with less text are skipped (empty / title only)

MAX_UPLOAD_MB = 50
MAX_LIBRARY_MB = 50        # everything one library (all its subjects) may take
MAX_SUBJECTS = 12          # subjects one library may hold
MAX_PAGES_PER_FILE = 600
MAX_SUBJECT_NAME = 60
EMBED_BATCH = 32

_RESERVED = {"con", "prn", "aux", "nul", "com1", "lpt1"}


class LibraryError(Exception):
    """A problem the student can understand (shown as-is in the app)."""


def data_dir():
    """The library folder of the visitor this thread is serving.

    Every visitor has a workspace of their own (see core/tenant.py); with no
    visitor set, this is the old shared ``user_data/subjects`` folder.
    """

    return context.path("subjects") or DATA_DIR


# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------

def _slugify(name):
    slug = re.sub(r"[^\w\-]+", "-", name.strip().lower(), flags=re.UNICODE)
    slug = slug.strip("-_")

    if not slug:
        slug = "s-" + hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]

    if slug in _RESERVED:
        slug = "s-" + slug

    return slug


def _subject_dir(slug):
    # The slug always comes from _slugify, but check anyway: it becomes a path.
    if not re.fullmatch(r"[\w\-]+", slug or ""):

        raise LibraryError("Invalid subject.")

    d = data_dir() / slug

    if not d.is_dir():
        raise LibraryError("This subject does not exist.")

    return d


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_json(path, obj):
    # Write to a temp file first, so a crash never leaves a half-written file.
    tmp = path.with_name(path.name + ".tmp")

    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)

    tmp.replace(path)


def _write_embeddings(path, matrix):
    tmp = path.with_name(path.name + ".tmp")

    with open(tmp, "wb") as f:
        np.save(f, matrix)

    tmp.replace(path)



def _load_state(d):
    """Return (meta, chunks, embeddings) of a subject and check they match."""

    meta = _read_json(d / "meta.json")
    chunks = _read_json(d / "chunks.json")

    emb_path = d / "embeddings.npy"

    if emb_path.exists():
        emb = np.load(emb_path)
    else:
        emb = np.zeros((0, 0), dtype=np.float32)

    if len(chunks) != emb.shape[0]:
        raise LibraryError(
            "The subject index is out of sync. "
            "Delete the subject and upload its files again."
        )

    return meta, chunks, emb


def _save_state(d, meta, chunks, emb):
    # Order matters: if the app crashes in the middle, _load_state notices.
    _write_embeddings(d / "embeddings.npy", emb)
    _write_json(d / "chunks.json", chunks)
    _write_json(d / "meta.json", meta)


def _fix_spaced_letters(text):

    # "Q U A N T I Z E D" -> "QUANTIZED" (pypdf sometimes splits words)
    pattern = r"\b(?:[A-Za-z0-9&\-] ){2,}[A-Za-z0-9&\-]\b"
    text = re.sub(pattern, lambda m: m.group(0).replace(" ", ""), text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _lecture_name(filename):
    stem = Path(filename).stem
    name = re.sub(r"\s+", " ", stem.replace("_", " ")).strip()
    return name or stem


def _drop_source(chunks, emb, source):
    keep = [i for i, c in enumerate(chunks) if c["source"] != source]

    chunks = [chunks[i] for i in keep]

    if emb.shape[0]:
        emb = emb[keep]

    return chunks, emb


# ---------------------------------------------------------------------
# Subjects
# ---------------------------------------------------------------------

def create_subject(name):
    name = " ".join((name or "").split())

    if not name:

        raise LibraryError("Write a subject name first.")

    if len(name) > MAX_SUBJECT_NAME:
        raise LibraryError(
            f"The subject name is too long (max {MAX_SUBJECT_NAME} characters)."
        )

    if len(list_subjects()) >= MAX_SUBJECTS:
        raise LibraryError(
            f"Your library already has {MAX_SUBJECTS} subjects. "
            "Delete one to make room for another."
        )

    slug = _slugify(name)
    d = data_dir() / slug

    if d.exists():
        raise LibraryError("A subject with this name already exists.")

    (d / "files").mkdir(parents=True)

    _write_json(
        d / "meta.json",
        {
            "name": name,
            "created": time.strftime("%Y-%m-%d %H:%M"),
            "files": {},
        },
    )
    _write_json(d / "chunks.json", [])

    return slug


def usage_bytes():
    """Bytes the whole library takes on disk: PDFs plus search index."""

    if not data_dir().exists():

        return 0

    total = 0

    for path in data_dir().rglob("*"):

        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            continue

    return total


def list_subjects():
    """[{slug, name, n_files, n_chunks}], sorted by name."""

    if not data_dir().exists():

        return []

    subjects = []

    for d in sorted(data_dir().iterdir()):

        if not (d / "meta.json").exists():
            continue

        try:
            meta = _read_json(d / "meta.json")
            n_chunks = len(_read_json(d / "chunks.json"))
        except (OSError, ValueError):
            continue

        subjects.append(
            {
                "slug": d.name,
                "name": meta.get("name", d.name),
                "n_files": len(meta.get("files", {})),
                "n_chunks": n_chunks,
            }
        )

    subjects.sort(key=lambda s: s["name"].lower())

    return subjects


def rename_subject(slug, new_name):
    """Change the display name of a subject (the slug and files stay)."""

    new_name = " ".join((new_name or "").split())

    if not new_name:
        raise LibraryError("Write a subject name first.")

    if len(new_name) > MAX_SUBJECT_NAME:
        raise LibraryError(
            f"The subject name is too long (max {MAX_SUBJECT_NAME} characters)."
        )

    other = _slugify(new_name)
    if other != slug and (data_dir() / other).exists():
        raise LibraryError("A subject with this name already exists.")

    d = _subject_dir(slug)
    meta = _read_json(d / "meta.json")
    meta["name"] = new_name
    _write_json(d / "meta.json", meta)


def delete_subject(slug):
    shutil.rmtree(_subject_dir(slug))



def list_files(slug):
    """[{source, lecture, pages, kept, added}] of the uploaded files."""

    meta = _read_json(_subject_dir(slug) / "meta.json")

    return [
        {"source": name, **info}
        for name, info in sorted(meta.get("files", {}).items())
    ]


# ---------------------------------------------------------------------
# Upload + indexing
# ---------------------------------------------------------------------

def extract_pages(data):
    """Text of every page of a PDF (bytes in, list of strings out)."""

    try:
        reader = PdfReader(io.BytesIO(data))

        if reader.is_encrypted:
            if not reader.decrypt(""):
                raise LibraryError("This PDF is password-protected.")

        n_pages = len(reader.pages)

        if n_pages > MAX_PAGES_PER_FILE:
            raise LibraryError(
                f"This PDF has {n_pages} pages (max {MAX_PAGES_PER_FILE}). "
                "Split it into smaller files."

            )

        texts = []

        for page in reader.pages:
            try:
                texts.append((page.extract_text() or "").strip())
            except Exception:
                texts.append("")

        return texts

    except LibraryError:
        raise
    except Exception:
        raise LibraryError("Could not read this file. Is it a valid PDF?")


def add_pdf(slug, filename, data, encode_fn, progress=None):
    """
    Add (or replace) one PDF in a subject.

    encode_fn(list_of_texts) -> normalized embeddings (n, dim)
    progress(done, total) is called while the slides are embedded.

    Returns a report: file, lecture, pages, kept, skipped_empty,
    skipped_duplicate, warning (None or a message).
    """

    d = _subject_dir(slug)

    filename = Path(filename or "").name  # never trust folders in a name


    if not filename.lower().endswith(".pdf"):
        raise LibraryError("Only PDF files are supported for now.")

    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise LibraryError(f"This file is bigger than {MAX_UPLOAD_MB} MB.")

    meta, chunks, emb = _load_state(d)

    # Uploading the same file name again replaces the old version.
    replacing = filename in meta["files"]

    # A library has a size budget, so one visitor cannot fill the shared disk.
    old_bytes = 0
    if replacing:
        old_path = d / "files" / filename
        try:
            old_bytes = old_path.stat().st_size
        except OSError:
            old_bytes = 0

    extra = len(data) - old_bytes
    if extra > 0:
        used = usage_bytes()
        if used + extra > MAX_LIBRARY_MB * 1024 * 1024:
            raise LibraryError(
                f"Your library is full: {used / (1024 * 1024):.1f} MB of "
                f"{MAX_LIBRARY_MB} MB used. Remove a subject or a file to make room."
            )

    if replacing:
        chunks, emb = _drop_source(chunks, emb, filename)

    pages_text = extract_pages(data)
    lecture = _lecture_name(filename)
    stem = Path(filename).stem

    seen = {c["text"].split("\n", 1)[-1] for c in chunks}

    new_chunks = []
    skipped_empty = 0
    skipped_duplicate = 0

    for page_number, raw in enumerate(pages_text, start=1):

        text = _fix_spaced_letters(raw)

        if len(text) < MIN_CHARS:
            skipped_empty += 1
            continue

        if text in seen:

            skipped_duplicate += 1
            continue

        seen.add(text)

        new_chunks.append(
            {
                "id": f"{stem}_p{page_number}",
                "lecture": lecture,
                "page": page_number,
                "source": filename,
                "text": f"[{lecture}]\n{text}",
            }
        )

    # ---- embeddings (the slow part) ----

    if new_chunks:

        texts = [c["text"] for c in new_chunks]
        parts = []

        for start in range(0, len(texts), EMBED_BATCH):

            part = np.asarray(
                encode_fn(texts[start:start + EMBED_BATCH]),
                dtype=np.float32,
            )

            parts.append(part)

            if progress:

                progress(min(start + EMBED_BATCH, len(texts)), len(texts))

        new_emb = np.vstack(parts)

        if emb.shape[0] and emb.shape[1] != new_emb.shape[1]:
            raise LibraryError(
                "The embedding model changed since this subject was created. "
                "Delete the subject and upload its files again."
            )

        emb = new_emb if emb.shape[0] == 0 else np.vstack([emb, new_emb])
        chunks = chunks + new_chunks

    # ---- save ----

    (d / "files" / filename).write_bytes(data)

    meta["files"][filename] = {
        "lecture": lecture,
        "pages": len(pages_text),
        "kept": len(new_chunks),
        "added": time.strftime("%Y-%m-%d %H:%M"),
    }

    _save_state(d, meta, chunks, emb)

    # ---- friendly warning ----

    warning = None
    n_pages = len(pages_text)

    if n_pages and skipped_empty == n_pages:

        warning = (
            "No readable text in this file (a scanned or image-only PDF). "
            "Nothing was added."
        )
    elif n_pages and skipped_empty / n_pages >= 0.3:
        warning = (
            f"{skipped_empty} of {n_pages} pages have no readable text "
            "(screenshots or images), so they were skipped."
        )

    return {
        "file": filename,
        "lecture": lecture,
        "pages": n_pages,
        "kept": len(new_chunks),
        "skipped_empty": skipped_empty,
        "skipped_duplicate": skipped_duplicate,
        "warning": warning,
    }


def remove_file(slug, filename):
    d = _subject_dir(slug)
    filename = Path(filename or "").name

    meta, chunks, emb = _load_state(d)

    if filename not in meta["files"]:
        raise LibraryError("This file is not in the subject.")

    chunks, emb = _drop_source(chunks, emb, filename)


    del meta["files"][filename]

    pdf = d / "files" / filename

    if pdf.exists():
        pdf.unlink()

    _save_state(d, meta, chunks, emb)


def add_recording(slug, filename, lecture, new_chunks, encode_fn, progress=None):
    """Add (or replace) the text of one lecture recording in a subject.

    new_chunks are the entries built by core.recording: the transcript, and
    optionally the script and the notes. They are embedded and stored exactly
    like slides, so search and the tutor find them the same way.
    """

    d = _subject_dir(slug)

    filename = Path(filename or "").name

    if not filename:
        raise LibraryError("Missing file name.")

    meta, chunks, emb = _load_state(d)

    if filename in meta["files"]:
        chunks, emb = _drop_source(chunks, emb, filename)

    seen = {c["text"] for c in chunks}
    kept = []

    for chunk in new_chunks:

        if chunk["text"] in seen:
            continue

        seen.add(chunk["text"])
        kept.append(chunk)

    if kept:

        texts = [c["text"] for c in kept]
        parts = []

        for start in range(0, len(texts), EMBED_BATCH):

            part = np.asarray(
                encode_fn(texts[start:start + EMBED_BATCH]),
                dtype=np.float32,
            )

            parts.append(part)

            if progress:
                progress(min(start + EMBED_BATCH, len(texts)), len(texts))

        new_emb = np.vstack(parts)

        if emb.shape[0] and emb.shape[1] != new_emb.shape[1]:
            raise LibraryError(
                "The embedding model changed since this subject was created. "
                "Delete the subject and upload its files again."
            )

        emb = new_emb if emb.shape[0] == 0 else np.vstack([emb, new_emb])
        chunks = chunks + kept

    meta["files"][filename] = {
        "lecture": lecture,
        "pages": 0,
        "kept": len(kept),
        "added": time.strftime("%Y-%m-%d %H:%M"),
        "kind": "recording",
    }

    _save_state(d, meta, chunks, emb)

    return {"file": filename, "lecture": lecture, "kept": len(kept)}


# ---------------------------------------------------------------------
# Search (same formula as the main app: 0.5 meaning + 0.5 words)
# ---------------------------------------------------------------------

def _min_max(scores):
    if scores.max() == scores.min():
        return np.zeros_like(scores)

    return (scores - scores.min()) / (scores.max() - scores.min())


def load_index(slug):
    """Everything needed to search a subject, or None if it has no slides."""

    d = _subject_dir(slug)
    meta, chunks, emb = _load_state(d)

    if not chunks:
        return None

    docs = [c["text"] for c in chunks]


    tfidf = TfidfVectorizer(lowercase=True, stop_words="english")

    try:
        sparse = tfidf.fit_transform(docs)
    except ValueError:
        # Only stop words in the whole subject: search by meaning only.
        tfidf, sparse = None, None

    return {
        "slug": slug,
        "name": meta["name"],
        "chunks": chunks,
        "dense": emb,
        "tfidf": tfidf,
        "sparse": sparse,
    }


def search(index, query, query_dense, alpha=0.5, top_k=3, reranker=None,
           rerank_pool=10):
    """Top slides for a question. Same result shape as the app's hybrid_search.

    When a cross-encoder reranker is given, the best `rerank_pool` hybrid
    results are re-scored by it and the top_k are taken from that order.
    Measured on this project's eval set: Hit@3 83% -> 88%.
    """

    query_dense = np.asarray(query_dense, dtype=np.float32).reshape(-1)

    dense_scores = index["dense"] @ query_dense

    if index["tfidf"] is not None:
        sparse_scores = (
            index["sparse"] @ index["tfidf"].transform([query]).T
        ).toarray().ravel()
    else:
        sparse_scores = np.zeros_like(dense_scores)


    hybrid = alpha * _min_max(dense_scores) + (1 - alpha) * _min_max(sparse_scores)

    pool = max(top_k, rerank_pool) if reranker is not None else top_k
    top = np.argsort(hybrid)[::-1][:pool]

    if reranker is not None:
        pairs = [(query, index["chunks"][i]["text"]) for i in top]
        ce_scores = reranker.predict(pairs)
        top = [top[j] for j in np.argsort(ce_scores)[::-1][:top_k]]

    return [
        {
            "id": index["chunks"][i]["id"],
            "lecture": index["chunks"][i]["lecture"],
            "page": index["chunks"][i]["page"],
            "source": index["chunks"][i].get("source", ""),
            "text": index["chunks"][i]["text"],
            "score": float(hybrid[i]),
        }
        for i in top
    ]


def list_lectures(index):
    """Lecture names of a subject, in page order, each once."""

    seen = []

    for c in index["chunks"]:
        if c["lecture"] not in seen:
            seen.append(c["lecture"])

    return seen


def lecture_chunks(index, lecture):
    """All chunks of one lecture, ordered by page."""

    return sorted(
        (c for c in index["chunks"] if c["lecture"] == lecture),
        key=lambda c: c["page"],
    )
