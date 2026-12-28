"""Lecture recordings: audio in, transcript + script + notes out.

The audio is transcribed by Groq's Whisper endpoint (free plan). The text is
then turned into a written script and a set of study notes, and both are
indexed next to the slides so the tutor and the search can use them.

No Streamlit in here, so the pieces can be tested on their own.
"""

import re

GROQ_TRANSCRIBE_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
TRANSCRIBE_MODEL = "whisper-large-v3"

MAX_AUDIO_MB = 25
AUDIO_EXTS = (
    ".mp3", ".m4a", ".wav", ".ogg", ".oga", ".opus",
    ".webm", ".flac", ".aac", ".mp4",
)

CHUNK_CHARS = 900
MIN_CHUNK_CHARS = 120
LLM_PART_CHARS = 7000


class RecordingError(Exception):
    """A problem the student can understand (shown as-is in the app)."""


def is_audio(filename):
    name = (filename or "").lower()
    return any(name.endswith(ext) for ext in AUDIO_EXTS)


def minute_label(seconds):
    seconds = int(max(0, seconds or 0))
    return f"{seconds // 60}:{seconds % 60:02d}"


# ---------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------

def transcribe(audio_bytes, filename, api_key, language=None, timeout=900):
    """Groq Whisper. Returns {text, segments[{start,end,text}], duration}."""

    if not api_key:
        raise RecordingError(
            "محتاج مفتاح Groq للتفريغ. حطه في الإعدادات أو في .env."
        )

    if len(audio_bytes) > MAX_AUDIO_MB * 1024 * 1024:
        raise RecordingError(
            f"الملف أكبر من {MAX_AUDIO_MB} ميجا. قصّه جزئين أو صدّره بجودة أقل."
        )

    try:
        import requests
    except ImportError:
        raise RecordingError("مكتبة requests مش متثبتة.")

    data = {
        "model": TRANSCRIBE_MODEL,
        "response_format": "verbose_json",
        "temperature": "0",
    }

    if language:
        data["language"] = language

    try:
        reply = requests.post(
            GROQ_TRANSCRIBE_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": (filename, audio_bytes)},
            data=data,
            timeout=timeout,
        )
    except Exception as exc:
        raise RecordingError(f"مش قادر أوصل لـ Groq: {exc}")

    if reply.status_code != 200:
        raise RecordingError(
            f"Groq رفض الملف ({reply.status_code}): {reply.text[:300]}"
        )

    try:
        payload = reply.json()
    except ValueError:
        raise RecordingError("رد غير مفهوم من Groq.")

    segments = []

    for item in payload.get("segments") or []:

        text = (item.get("text") or "").strip()

        if not text:
            continue

        segments.append(
            {
                "start": float(item.get("start") or 0),
                "end": float(item.get("end") or 0),
                "text": text,
            }
        )

    text = (payload.get("text") or "").strip()

    if not segments and text:
        segments = [{"start": 0.0, "end": 0.0, "text": text}]

    if not text and segments:
        text = " ".join(segment["text"] for segment in segments)

    if not text:
        raise RecordingError("التسجيل فاضي، مفيش كلام اتفهم منه.")

    return {
        "text": text,
        "segments": segments,
        "duration": float(payload.get("duration") or 0),
    }


# ---------------------------------------------------------------------
# Splitting into searchable pieces
# ---------------------------------------------------------------------

def chunk_segments(segments, chunk_chars=CHUNK_CHARS):
    """Group the transcript into blocks of roughly chunk_chars characters."""

    blocks = []
    buffer = []
    size = 0
    start = None

    for segment in segments:

        text = (segment.get("text") or "").strip()

        if not text:
            continue

        if start is None:
            start = segment.get("start") or 0.0

        buffer.append(text)
        size += len(text) + 1

        if size >= chunk_chars:

            blocks.append(
                {"start": start, "text": " ".join(buffer).strip()}
            )
            buffer = []
            size = 0
            start = None

    if buffer:

        joined = " ".join(buffer).strip()

        if blocks and len(joined) < MIN_CHUNK_CHARS:
            blocks[-1]["text"] = (blocks[-1]["text"] + " " + joined).strip()
        elif joined:
            blocks.append({"start": start or 0.0, "text": joined})

    return blocks


def transcript_chunks(segments, lecture, source, stem):
    """Index entries for the transcript, one per block, marked by minute."""

    chunks = []

    for position, block in enumerate(chunk_segments(segments)):

        label = minute_label(block["start"])

        chunks.append(
            {
                "id": f"{stem}_t{position}",
                "lecture": lecture,
                "page": int(block["start"] // 60),
                "source": source,
                "text": f"[{lecture} · دقيقة {label}]\n{block['text']}",
            }
        )

    return chunks


def text_chunks(text, lecture, source, stem, tag):
    """Index entries for a generated script or notes."""

    parts = [part.strip() for part in re.split(r"\n{2,}", text or "") if part.strip()]

    blocks = []
    buffer = []
    size = 0

    for part in parts:

        buffer.append(part)
        size += len(part) + 2

        if size >= CHUNK_CHARS:
            blocks.append("\n\n".join(buffer))
            buffer = []
            size = 0

    if buffer:
        blocks.append("\n\n".join(buffer))

    chunks = []

    for position, block in enumerate(blocks):

        if len(block) < MIN_CHUNK_CHARS and len(blocks) > 1:
            continue

        chunks.append(
            {
                "id": f"{stem}_{tag}{position}",
                "lecture": lecture,
                "page": position + 1,
                "source": source,
                "text": f"[{lecture} · {tag}]\n{block}",
            }
        )

    return chunks


def split_for_llm(text, size=LLM_PART_CHARS):
    """Cut a long transcript on sentence ends so each part fits a request."""

    text = (text or "").strip()

    if len(text) <= size:
        return [text] if text else []

    parts = []
    start = 0

    while start < len(text):

        end = min(start + size, len(text))

        if end < len(text):

            cut = text.rfind(".", start, end)

            if cut == -1 or cut <= start + size // 2:
                cut = text.rfind(" ", start, end)

            if cut > start:
                end = cut + 1

        piece = text[start:end].strip()

        if piece:
            parts.append(piece)

        start = end

    return parts


# ---------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------

SCRIPT_RULES = """Turn this spoken lecture into a written script the student can revise from.

Rules:
1. Keep the order the lecturer used. Keep every definition, formula, example
   and number that was said.
2. Remove the spoken noise: repetitions, "يعني", "طيب", false starts, and
   anything that is only classroom admin.
3. Use short headed sections. A heading names the idea, not the minute.
4. Keep technical terms in English even when the lecture is in Arabic.
5. Do not invent anything that was not said. If a sentence is unclear, leave
   it out rather than guess.
6. Write math only inside $...$ ."""

NOTES_RULES = """Turn this spoken lecture into study notes.

Rules:
1. Short bullets, not paragraphs.
2. Cover: definitions, how each thing works, formulas, worked examples, and
   any exam hint the lecturer gave ("دي بتيجي في الامتحان", "ركزوا هنا").
3. Mark each bullet with one of: تعريف، طريقة عمل، مثال، امتحان.
4. Keep technical terms in English.
5. Nothing that was not said.
6. Write math only inside $...$ ."""


def part_prompt(kind, part, index, total, language_rule):
    rules = SCRIPT_RULES if kind == "script" else NOTES_RULES
    label = "script" if kind == "script" else "notes"

    return f"""{rules}

This is part {index} of {total} of the lecture transcript. Work only on this
part, and do not add an introduction or a conclusion.

Transcript:
{part}

{language_rule}

Write the {label} for this part now."""


def merge_prompt(kind, pieces, language_rule):
    label = "script" if kind == "script" else "notes"
    rules = SCRIPT_RULES if kind == "script" else NOTES_RULES

    joined = "\n\n---\n\n".join(pieces)

    return f"""{rules}

Below are {len(pieces)} parts of the same lecture, already written up
separately. Join them into one clean {label}: remove the repeats that appear
in two parts, keep the order, and do not add anything new.

{joined}

{language_rule}

Write the final {label} now."""


def title_prompt(transcript_head, language_rule):
    return f"""Give this lecture a short title, 3 to 6 words, no quotes,
no full stop. Answer with the title only.

{transcript_head[:1500]}

{language_rule}"""
