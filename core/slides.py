"""Render a slide (a page of an uploaded PDF) to a small cached PNG.

Uses PyMuPDF (import name ``fitz``), a free pip wheel that works on
Streamlit Cloud with no system packages. Rendered pages are cached under
user_data/previews/ so each slide is rendered at most once.

This module does not import Streamlit, so it can be tested on its own.
"""

import hashlib
from pathlib import Path

from core import context, library

BASE_DIR = Path(__file__).resolve().parent.parent
PREVIEW_DIR = BASE_DIR / "user_data" / "previews"   # default, when no visitor is set


def previews_dir():
    """Rendered slides of the visitor this thread is serving."""

    return context.path("previews") or PREVIEW_DIR

ZOOM = 1.6            # ~115 dpi: readable but small
MAX_PAGES = 2000      # safety


class SlideError(Exception):
    """A problem the student can understand (shown as-is in the app)."""


def _fitz():
    try:
        import pymupdf
        return pymupdf
    except ImportError:
        try:
            import fitz
            return fitz
        except ImportError:
            raise SlideError(
            "Slide previews need the pymupdf package "
            "(pip install pymupdf, already in requirements.txt)."
        )


def render_slide(slug, source, page, preview_dir=None):
    """Render one PDF page to PNG; returns the cached file's Path.

    slug: subject slug. source: the PDF file name inside the subject.
    page: 1-based page number.
    """

    source = Path(source or "").name          # never trust folders in a name

    if not source:
        raise SlideError("This slide's file is unknown.")

    try:
        page = int(page)
    except (TypeError, ValueError):
        raise SlideError("This slide's page is unknown.")

    if page < 1 or page > MAX_PAGES:
        raise SlideError("This slide's page is out of range.")

    pdf = library.data_dir() / slug / "files" / source

    if not pdf.exists():
        raise SlideError(
            "The original PDF is not on this machine. "
            "Re-upload it (or restore a backup) to see slide previews."
        )

    cache_dir = Path(preview_dir) if preview_dir else previews_dir()
    key = hashlib.sha1(
        f"{slug}|{source}|{page}|{ZOOM}".encode("utf-8")
    ).hexdigest()[:16]
    out = cache_dir / f"{key}.png"

    if out.exists():
        return out

    fitz = _fitz()

    try:
        doc = fitz.open(pdf)
    except Exception:
        raise SlideError("Could not open the original PDF.")

    with doc:
        if page > doc.page_count:
            raise SlideError("This slide's page is out of range.")
        pix = doc[page - 1].get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM))
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.png")
        pix.save(tmp)
        tmp.replace(out)

    return out
