"""What the tutor remembers between sessions.

One small JSON file per subject: which slides the student got wrong, and
which ones he finished. The tutor starts from the weak ones next time.
"""

import json
from pathlib import Path

FILENAME = "tutor_progress.json"


def key(lecture, page):
    return f"{lecture}|{page}"


def _path(data_dir, slug):
    return Path(data_dir) / slug / FILENAME


def load(data_dir, slug):
    """{"weak": [...], "done": [...]} — always a usable dict."""

    empty = {"weak": [], "done": []}

    if not slug:
        return empty

    path = _path(data_dir, slug)

    if not path.exists():
        return empty

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return empty

    if not isinstance(data, dict):
        return empty

    if not isinstance(data.get("weak"), list):
        data["weak"] = []

    if not isinstance(data.get("done"), list):
        data["done"] = []

    return data


def save(data_dir, slug, data):
    if not slug:
        return

    path = _path(data_dir, slug)

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        tmp.replace(path)
    except OSError:
        pass


def add_weak(data, lecture, page, question="", when=""):
    """Remember that this slide did not land."""

    wanted = key(lecture, page)

    for item in data["weak"]:

        if key(item.get("lecture"), item.get("page")) == wanted:
            item["hits"] = int(item.get("hits") or 1) + 1
            if question:
                item["question"] = question
            return data

    data["weak"].append(
        {
            "lecture": lecture,
            "page": page,
            "question": question,
            "hits": 1,
            "at": when,
        }
    )

    return data


def mark_done(data, lecture, page):
    """This slide landed: forget it as a weak point, remember it as done."""

    wanted = key(lecture, page)

    if wanted not in data["done"]:
        data["done"].append(wanted)

    data["weak"] = [
        item
        for item in data["weak"]
        if key(item.get("lecture"), item.get("page")) != wanted
    ]

    return data


def weak_keys(data):
    return [key(item.get("lecture"), item.get("page")) for item in data["weak"]]


def weak_chunks(index, data, lecture=None):
    """The stored slides that are still weak, in page order."""

    wanted = set(weak_keys(data))

    if not wanted:
        return []

    out = []

    for chunk in index.get("chunks") or []:

        if lecture is not None and chunk.get("lecture") != lecture:
            continue

        if key(chunk.get("lecture"), chunk.get("page")) in wanted:
            out.append(chunk)

    return out
