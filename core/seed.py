"""Auto-index lecture PDFs committed in the repo's ``data/`` folder.

Free hosting (Streamlit Cloud) wipes the disk on every restart, so uploads
disappear. The fix: keep the PDFs in the repo itself.

    data/<Subject Name>/*.pdf

On startup each PDF found there is indexed into a subject with the folder's
name (created if missing). Indexing a few PDFs once is much cheaper than
re-uploading by hand after every restart.

A subject or file the student removes in the app stays removed: the removal
is remembered in the settings table and syncing never brings it back.

This module does not import Streamlit, so it can be tested on its own.
"""

from pathlib import Path

from core import library, store

BASE_DIR = Path(__file__).resolve().parent.parent
REPO_DATA_DIR = BASE_DIR / "data"

_SKIP_SUBJECT = "seed_skip_subject::"   # + subject slug -> True
_SKIP_FILE = "seed_skip_file::"         # + slug + "::" + filename -> True


def scan(repo_dir=None):
    """{subject name: [pdf Path, ...]} found in the repo data folder."""

    root = Path(repo_dir) if repo_dir else REPO_DATA_DIR
    found = {}

    if not root.is_dir():
        return found

    for subject_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        pdfs = sorted(
            p for p in subject_dir.iterdir()
            if p.is_file() and p.suffix.lower() == ".pdf"
        )
        if pdfs:
            found[subject_dir.name] = pdfs

    return found


def _subject_by_name(name):
    wanted = " ".join(name.split()).lower()
    for s in library.list_subjects():
        if " ".join(s["name"].split()).lower() == wanted:
            return s["slug"]
    return None


def mark_subject_removed(name):
    """Remember that a repo-data subject was deleted on purpose."""

    slug = library._slugify(name)
    store.set_setting("", _SKIP_SUBJECT + slug, True)


def mark_file_removed(subject_slug, filename):
    """Remember that a repo-data file was removed on purpose."""

    store.set_setting("", _SKIP_FILE + f"{subject_slug}::{filename}", True)


def sync(encode_fn, repo_dir=None, progress=None):
    """Index every repo-data PDF that is not indexed yet.

    encode_fn: same embedding function the library uses.
    progress(done, total) is forwarded from the library while embedding.

    Returns a list of human-readable report dicts:
    {"kind": "ok"|"error", "subject", "text"}
    """

    reports = []

    for name, pdfs in scan(repo_dir).items():
        slug = library._slugify(name)

        if store.get_setting("", _SKIP_SUBJECT + slug, False):
            continue

        existing = _subject_by_name(name)

        if existing is None:
            try:
                existing = library.create_subject(name)
            except library.LibraryError as e:
                reports.append({"kind": "error", "subject": name, "text": str(e)})
                continue

        slug = existing
        try:
            have = {f["source"] for f in library.list_files(slug)}
        except library.LibraryError:
            have = set()

        for pdf in pdfs:
            if pdf.name in have:
                continue
            if store.get_setting("", _SKIP_FILE + f"{slug}::{pdf.name}", False):
                continue
            try:
                rep = library.add_pdf(
                    slug, pdf.name, pdf.read_bytes(), encode_fn,
                    progress=progress,
                )
                reports.append({
                    "kind": "ok",
                    "subject": name,
                    "text": (
                        f"{name}: indexed {pdf.name} "
                        f"({rep['kept']} of {rep['pages']} pages)."
                    ),
                })
            except (library.LibraryError, OSError) as e:
                reports.append({
                    "kind": "error",
                    "subject": name,
                    "text": f"{name}: could not index {pdf.name}: {e}",
                })

    return reports
