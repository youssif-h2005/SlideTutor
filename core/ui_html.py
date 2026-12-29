"""HTML the app renders with unsafe_allow_html.

Lecture names come from the student's own file names and several of these
values come from model output, so nothing here is trusted: every value is
escaped in this one place. Before this module existed, a lecture called
"<b>Week 1</b>" was rendered as bold text and a model reply containing a tag
was rendered as markup.

Pure Python (no Streamlit) so the escaping can be tested on its own.
"""

import html


def esc(value):
    """Text that is safe inside HTML."""

    return html.escape("" if value is None else str(value))


def brand_html(n_lectures, n_slides):
    """Top bar: the app's own name and the size of the library."""

    return (
        "<div class='topbar'>"
        "<div class='brand'>"
        "<span class='logo'>ST</span>"
        "<span>SlideTutor</span>"
        "</div>"
        f"<div class='chip'>{esc(n_lectures)} lectures · "
        f"{esc(n_slides)} slides</div>"
        "</div>"
    )


def task_card_html(title, lines, floating=False):
    """The small side card that says what the answer is built on."""

    css_class = "task-card floating" if floating else "task-card"

    body = "<br>".join(esc(line) for line in lines)

    return (
        f'<div class="{css_class}">'
        '<div class="task-title">'
        f"<span>Task</span> {esc(title)}"
        "</div>"
        f'<div class="task-body">{body}</div>'
        "</div>"
    )


def key_info_html(importance):
    """Flashcard header: how important this point is."""

    importance = "medium" if importance is None else str(importance)

    badge_color = (
        "#e8734a"
        if importance.strip().lower() == "high"
        else "#8a8a8a"
    )

    return (
        "<div style='display:flex; justify-content:space-between; "
        "align-items:center; margin-top:20px; margin-bottom:8px;'>"
        "<span style='font-size:13px; opacity:0.7;'>KEY INFO</span>"
        "<span style='font-size:11px; font-weight:600; "
        "text-transform:uppercase; letter-spacing:0.03em; padding:3px 10px; "
        "border-radius:999px; "
        f"color:white; background:{badge_color};'>{esc(importance)}</span>"
        "</div>"
    )


def citation_html(lecture, page, score):
    """One slide in the "Slides used" list."""

    try:
        score_text = f"{float(score):.2f}"
    except (TypeError, ValueError):
        score_text = ""

    return (
        f"\n**{esc(lecture)} · p.{esc(page)}**\n"
        f"<span class='score'>\nscore {score_text}\n</span>\n"
    )


def reference_html(name, lecture, page_label=""):
    """One row of the study reference: term or formula plus its source."""

    return (
        f"**{esc(name)}**  "
        f"<span class='ref-src'>{esc(lecture)}{esc(page_label)}</span>"
    )
