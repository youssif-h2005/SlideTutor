"""Handwriting and photos: image or scanned PDF in, text out.

The pages are rendered to PNG and sent to a vision model, which transcribes
them exactly as written, Arabic and English, without translating. The text
is shown to the student for a quick fix before it is added to the subject.
"""

import base64

MAX_PAGES = 20
OCR_DPI = 150

OCR_PROMPT = """Transcribe everything written or printed in this image, exactly as it is.

Rules:
1. Keep Arabic in Arabic and English in English, exactly as written. Never translate.
2. Keep the order of the lines and the shape of the page: headings, bullets,
   numbered lists, tables and equations.
3. Write math inside $...$ .
4. If a word cannot be read, write [غير واضح] in its place. Do not guess it.
5. Answer with the text only. No title, no comment, no "here is the text"."""


class ScanError(Exception):
    """A problem the student can understand (shown as-is in the app)."""


def _fitz():
    try:
        import pymupdf
        return pymupdf
    except ImportError:
        pass

    try:
        import fitz
        return fitz
    except ImportError:
        raise ScanError("pymupdf مش متثبت. اكتب: pip install pymupdf")


def is_pdf(filename, data):
    name = (filename or "").lower()
    return name.endswith(".pdf") or (data[:4] == b"%PDF")


def pdf_pages_to_png(data, dpi=OCR_DPI, max_pages=MAX_PAGES):
    """One PNG per page, in order."""

    fitz = _fitz()

    try:
        document = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ScanError(f"مش قادر أفتح الملف: {exc}")

    pages = []

    try:

        for number, page in enumerate(document):

            if number >= max_pages:
                break

            try:
                pixmap = page.get_pixmap(dpi=dpi)
                pages.append(pixmap.tobytes("png"))
            except Exception as exc:
                raise ScanError(f"مش قادر أقرا الصفحة {number + 1}: {exc}")

    finally:
        document.close()

    if not pages:
        raise ScanError("الملف مفيهوش صفحات.")

    return pages


def data_url(png_bytes):
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def image_message(png_bytes, prompt=OCR_PROMPT):
    """A LangChain message with the page image inside it."""

    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": data_url(png_bytes)},
                },
            ],
        }
    ]


def clean_page_text(text):
    """Strip the wrappers a model sometimes adds around the transcription."""

    text = (text or "").strip()

    if not text:
        return ""

    for fence in ("```markdown", "```md", "```text", "```"):
        if text.startswith(fence):
            text = text[len(fence):].strip()
        if text.endswith("```"):
            text = text[: -3].strip()

    return text


def pages_to_chunks(pages_text, lecture, source, stem):
    """Index entries for a scanned file, one per page with text."""

    chunks = []

    for number, text in enumerate(pages_text, start=1):

        cleaned = clean_page_text(text)

        if len(cleaned) < 10:
            continue

        chunks.append(
            {
                "id": f"{stem}_s{number}",
                "lecture": lecture,
                "page": number,
                "source": source,
                "text": f"[{lecture} · صورة {number}]\n{cleaned}",
            }
        )

    return chunks
