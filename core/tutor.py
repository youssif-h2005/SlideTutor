"""Tutor mode: the app walks the student through the slides, one at a time.

The tutor explains a slide, asks one question about it, grades the student's
own words, and decides what to do next. All the prompt text and the small
state machine live here so app.py only has to draw the chat.
"""

VERDICTS = ("GOOD", "PARTIAL", "WEAK")

SKIP_MARK = "[SKIP]"


def is_skip(text):
    """The model decided this slide is only a title or course admin."""

    return (text or "").strip().upper().startswith(SKIP_MARK)

MIN_CHUNK_CHARS = 80
MAX_TRIES_PER_SLIDE = 2


def usable_chunks(index, lecture=None):
    """Slides worth teaching, in page order, skipping near-empty ones."""

    out = []

    for chunk in index["chunks"]:

        if lecture is not None and chunk["lecture"] != lecture:
            continue

        if len((chunk.get("text") or "").strip()) < MIN_CHUNK_CHARS:
            continue

        out.append(chunk)

    return out


def slide_header(chunk):
    return f"[{chunk['lecture']} p.{chunk['page']}]"


MODES = ("normal", "simpler", "deeper")


def lesson_prompt(chunk, language_rule, mode="normal"):
    """Explain one slide, then ask one question about it.

    mode: "normal" first pass, "simpler" after a weak answer, "deeper" when
    the student asks for more on the same slide.
    """

    if mode == "simpler":

        opener = (
            "The student did not get this slide the first time. Explain it "
            "again in the simplest possible way, with a concrete example if "
            "the slide has one, then ask a different, easier question."
        )

    elif mode == "deeper":

        opener = (
            "The student already got the basics of this slide. Go deeper on "
            "the same slide: the details, the exact terms, and how the parts "
            "connect. Do not move to another topic. Then ask a harder question."
        )

    else:

        opener = "Explain this slide, then check that the student understood it."

    return f"""You are a tutor taking one student through an AI course slide by slide.

{opener}

The slide:
{slide_header(chunk)}
{chunk['text']}

Rules:
1. Explain in 3 to 5 short sentences, as if the student knows nothing about
   the topic. Use only what the slide says. Do not bring outside knowledge.
2. Then ask exactly one question that checks understanding. It must be
   answerable from the slide alone, and it must not be a yes/no question.
3. Put the question last, alone on its final line, starting with "سؤال: "
   when you write in Arabic, or "Question: " when you write in English.
4. No preamble, no "sure", no closing offer to help.
5. Write math only inside $...$ .
6. If this slide is only a title page or course admin (lecturer name, course
   code, date, "welcome"), do not explain it and do not ask anything: answer
   with exactly [SKIP] and nothing else.
7. Never mention the slide number, the citation format, or the fact that you
   are reading slides. Teach the content itself.

{language_rule}"""


def grade_prompt(chunk, question, answer, language_rule):
    """Grade one student answer against the slide."""

    return f"""You are grading one student answer against a course slide.

The slide:
{slide_header(chunk)}
{chunk['text']}

The question you asked:
{question}

The student's answer:
{answer}

Reply in exactly this shape:
Line 1: one word, GOOD, PARTIAL or WEAK, in square brackets.
Then 1 to 3 short sentences: what the student got right, what is missing or
wrong, and the correct wording from the slide.

Rules:
- Grade only against the slide. If the answer is right but worded differently,
  it is GOOD.
- Do not praise and do not soften. Be direct but not harsh.
- Do not add knowledge that is not on the slide.
- Never comment on the question itself or on how it was written.

{language_rule}"""


def summary_prompt(weak, language_rule):
    """End-of-session summary of what needs another pass."""

    lines = "\n".join(
        f"- {slide_header(item)} {item.get('question', '')}"
        for item in weak
    ) or "- nothing"

    return f"""The student just finished a tutoring session. These slides were hard:

{lines}

Write a short closing note for the student:
1. What to revise first, in order.
2. One sentence on how to revise it.

No praise, no filler. Keep it under 80 words.

{language_rule}"""


def parse_grade(text):
    """(verdict, feedback) from the model's grading reply."""

    raw = (text or "").strip()
    verdict = "PARTIAL"

    upper = raw.upper()

    for name in VERDICTS:
        tag = f"[{name}]"
        if tag in upper:
            verdict = name
            idx = upper.index(tag)
            raw = (raw[:idx] + raw[idx + len(tag):]).strip()
            break

    return verdict, raw.strip()


def next_state(verdict, tries):
    """What to do after grading: move on, or explain this slide again."""

    if verdict == "GOOD":
        return "advance"

    if tries >= MAX_TRIES_PER_SLIDE:
        return "advance"

    return "retry"


def progress_line(index, total):
    if total <= 0:
        return ""
    return f"سلايد {index + 1} من {total}"
