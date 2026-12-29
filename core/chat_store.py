"""Saved Explain conversations (chat history), one JSON file per chat.

Stored under user_data/conversations/<subject>/<id>.json. On free hosting
(Streamlit Cloud) this storage is temporary: it resets when the app sleeps
or restarts.
"""

import json
import time
import uuid
from pathlib import Path

from core import context

CONV_DIR = Path(__file__).resolve().parent.parent / "user_data" / "conversations"


def conv_dir():
    """Saved chats of the visitor this thread is serving."""

    return context.path("conversations") or CONV_DIR


def _dir(slug):
    d = conv_dir() / (slug or "_general")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _path(slug, conv_id):
    return _dir(slug) / f"{conv_id}.json"


def list_conversations(slug):
    """Newest first: [{id, title, updated, turns}]."""
    out = []
    for f in _dir(slug).glob("*.json"):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        out.append(
            {
                "id": data.get("id", f.stem),
                "title": data.get("title", "Chat"),
                "updated": data.get("updated", ""),
                "turns": len(data.get("turns", [])),
            }
        )
    out.sort(key=lambda c: c["updated"], reverse=True)
    return out


def load_conversation(slug, conv_id):
    p = _path(slug, conv_id)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def save_conversation(slug, conv_id, turns):
    """Create or update a conversation from its turns; returns the id."""
    if not conv_id:
        conv_id = uuid.uuid4().hex[:12]
    first_q = turns[0].get("q", "") if turns else ""
    title = " ".join(str(first_q).split())[:48] or "Chat"
    now = time.strftime("%Y-%m-%d %H:%M")
    existing = load_conversation(slug, conv_id)
    data = {
        "id": conv_id,
        "title": title,
        "created": (existing or {}).get("created", now),
        "updated": now,
        "turns": turns[-50:],
    }
    _path(slug, conv_id).write_text(
        json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return conv_id


def delete_conversation(slug, conv_id):
    p = _path(slug, conv_id)
    if p.exists():
        p.unlink()
