"""A private workspace for every visitor of SlideTutor.

Before this module existed every visitor shared one ``user_data/`` folder, so
the public link showed one library to everybody, any visitor could delete
another visitor's subjects, and one visitor's uploads could fill the disk.

Now each visitor gets a folder of their own:

    user_data/visitors/<visitor id>/
        subjects/<slug>/      the visitor's own PDFs and search index
        study.db              quiz answers, settings, progress
        conversations/        saved chats
        previews/             rendered slide images
        visitor.json          first seen / last seen

``activate(visitor_id)`` creates that folder, points the storage modules at
it, and cleans up whatever an interrupted run left half-written, so a restart
of the free host always leaves a visitor with a working (if empty) library
instead of a broken one.

The visitor id comes from the caller (``app.py`` keeps it in the page URL), so
this module does not import Streamlit and can be tested on its own.
"""

import json
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from core import context, library, seed, store

BASE_DIR = Path(__file__).resolve().parent.parent
ROOT = BASE_DIR / "user_data" / "visitors"
TEMPLATE_DIR = BASE_DIR / "user_data" / "_template"

MB = 1024 * 1024

MAX_VISITORS = 100          # visitor folders kept on the free disk
MAX_TOTAL_MB = 400          # all visitor folders together
PRUNE_EVERY = 60            # seconds between two cleanup passes

_ID_RE = re.compile(r"^[0-9a-f]{32}$")

_last_prune = 0.0


class TenantError(Exception):
    """A problem the visitor can understand (shown as-is in the app)."""


@dataclass(frozen=True)
class Workspace:
    """Where one visitor's things live."""

    id: str
    root: Path
    is_new: bool = False

    @property
    def subjects(self):
        return self.root / "subjects"

    @property
    def db_path(self):
        return self.root / "study.db"

    @property
    def conversations(self):
        return self.root / "conversations"

    @property
    def previews(self):
        return self.root / "previews"

    @property
    def broken(self):
        return self.root / "broken"

    @property
    def marker(self):
        return self.root / "visitor.json"


# ---------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------

def new_id():
    """A random visitor id: 32 hex characters, impossible to guess."""

    return uuid.uuid4().hex


def is_valid_id(value):
    return bool(value) and bool(_ID_RE.match(str(value)))


def workspace(visitor_id):
    """Where this visitor's folder is (nothing is created yet)."""

    if not is_valid_id(visitor_id):
        raise TenantError("Invalid visitor id.")

    return Workspace(str(visitor_id), ROOT / str(visitor_id))


# ---------------------------------------------------------------------
# Switching the app over to one visitor
# ---------------------------------------------------------------------

def activate(visitor_id):
    """Point the storage modules at this visitor's own folder.

    Safe to call on every Streamlit rerun: it creates what is missing and
    cleans up what an interrupted run left behind.
    """

    ws = workspace(visitor_id)
    is_new = not ws.marker.exists()

    for folder in (ws.subjects, ws.conversations, ws.previews):
        folder.mkdir(parents=True, exist_ok=True)

    _bind(ws)
    _clean(ws)

    if not ws.db_path.exists():
        # Opens the database once so the schema exists before the app asks
        # it anything (store creates the tables on every connection).
        store.get_setting("", "workspace_ready", None)

    _touch(ws)
    prune(keep=ws.id)

    return Workspace(ws.id, ws.root, is_new=is_new)


def _bind(ws):
    """Make this thread work in this visitor's folder.

    A module-level path would be shared with every other session in the
    same process, so the binding lives in a context variable that each
    thread carries on its own (see core/context.py).
    """

    context.set_root(ws.root)


def _clean(ws):
    """Remove leftovers of a crash, and move damaged subjects aside."""

    for tmp in ws.root.rglob("*.tmp"):
        try:
            tmp.unlink()
        except OSError:
            pass

    for d in sorted(p for p in ws.subjects.iterdir() if p.is_dir()):
        problem = _subject_problem(d)
        if problem:
            _quarantine(ws, d, problem)


def _subject_problem(d):
    """Cheap, stat-only check: is this subject folder complete?"""

    meta = d / "meta.json"
    chunks = d / "chunks.json"

    if not meta.is_file() or not chunks.is_file():
        return "half-written"

    try:
        if chunks.stat().st_size > 2 and not (d / "embeddings.npy").is_file():
            return "index-missing"
    except OSError:
        return "unreadable"

    return None


def _quarantine(ws, d, problem):
    """Move a damaged subject out of the library instead of showing it."""

    name = d.name
    try:
        name = json.loads((d / "meta.json").read_text(encoding="utf-8")).get(
            "name", d.name
        )
    except (OSError, ValueError):
        pass

    target_dir = ws.broken
    target_dir.mkdir(parents=True, exist_ok=True)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    target = target_dir / f"{d.name}-{stamp}"
    n = 1
    while target.exists():
        n += 1
        target = target_dir / f"{d.name}-{stamp}-{n}"

    try:
        d.rename(target)
    except OSError:
        shutil.rmtree(d, ignore_errors=True)
        return

    try:
        with open(target_dir / "index.txt", "a", encoding="utf-8") as f:
            f.write(f"{stamp}\t{name}\t{problem}\n")
    except OSError:
        pass


def quarantined(ws):
    """Names of the subjects that were set aside as damaged."""

    index = ws.broken / "index.txt"

    if not index.is_file():
        return []

    names = []

    try:
        for line in index.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) >= 2:
                names.append(parts[1])
    except OSError:
        return []

    return names


def _touch(ws):
    now = time.strftime("%Y-%m-%d %H:%M:%S")

    try:
        data = json.loads(ws.marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {"created": now}

    data["last_seen"] = now

    tmp = ws.marker.with_name(ws.marker.name + ".tmp")

    try:
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(ws.marker)
    except OSError:
        pass


# ---------------------------------------------------------------------
# Disk budget: nobody can fill the free host
# ---------------------------------------------------------------------

def usage(ws):
    """Bytes this visitor's whole workspace takes."""

    return _dir_size(ws.root)


def usage_mb(ws):
    return usage(ws) / MB


def _dir_size(path):
    total = 0

    try:
        for p in Path(path).rglob("*"):
            try:
                if p.is_file():
                    total += p.stat().st_size
            except OSError:
                continue
    except OSError:
        return total

    return total


def _last_seen(d):
    marker = d / "visitor.json"

    try:
        return json.loads(marker.read_text(encoding="utf-8")).get("last_seen", "")
    except (OSError, ValueError):
        try:
            return time.strftime(
                "%Y-%m-%d %H:%M:%S", time.localtime(d.stat().st_mtime)
            )
        except OSError:
            return ""


def prune(keep=None, force=False):
    """Drop old visitor folders so the shared disk cannot fill up.

    Oldest visitor first, and never the visitor being served right now.
    Returns the ids that were removed.
    """

    global _last_prune

    if not ROOT.is_dir():
        return []

    if not force and time.time() - _last_prune < PRUNE_EVERY:
        return []

    _last_prune = time.time()

    entries = [
        (_last_seen(d), d)
        for d in ROOT.iterdir()
        if d.is_dir() and is_valid_id(d.name)
    ]
    entries.sort(key=lambda item: item[0])

    removed = []

    if len(entries) > MAX_VISITORS:
        for _, d in entries[: len(entries) - MAX_VISITORS]:
            if d.name == keep:
                continue
            shutil.rmtree(d, ignore_errors=True)
            removed.append(d.name)

        entries = [(t, d) for t, d in entries if d.exists()]

    budget = MAX_TOTAL_MB * MB
    total = sum(_dir_size(d) for _, d in entries)

    for _, d in entries:
        if total <= budget:
            break
        if not d.exists() or d.name == keep:
            continue
        total -= _dir_size(d)
        shutil.rmtree(d, ignore_errors=True)
        removed.append(d.name)

    return removed


# ---------------------------------------------------------------------
# The sample lecture every visitor starts with
# ---------------------------------------------------------------------

def _repo_slugs():
    return [library._slugify(name) for name in seed.scan()]


def install_sample(ws):
    """Copy the already-indexed sample lecture into a brand-new workspace.

    Building the index costs a model download and a few seconds of embedding,
    so it is built once (see save_sample) and copied from there.
    """

    if not ws.is_new or not TEMPLATE_DIR.is_dir():
        return False

    copied = False

    for src in sorted(p for p in TEMPLATE_DIR.iterdir() if p.is_dir()):
        dest = ws.subjects / src.name

        if dest.exists():
            continue

        shutil.copytree(src, dest)
        copied = True

    return copied


def save_sample(ws):
    """Snapshot the sample subjects this visitor has, for the next visitor."""

    for slug in _repo_slugs():
        src = ws.subjects / slug
        dest = TEMPLATE_DIR / slug

        if not src.is_dir() or dest.exists():
            continue

        if not (src / "meta.json").is_file() or not (src / "embeddings.npy").is_file():
            continue

        TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)

        tmp = TEMPLATE_DIR / (slug + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)

        try:
            shutil.copytree(src, tmp)
            tmp.replace(dest)
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------
# Starting over
# ---------------------------------------------------------------------

def reset(ws):
    """Empty this visitor's workspace. Nobody else is touched."""

    for folder in (ws.subjects, ws.conversations, ws.previews, ws.broken):
        shutil.rmtree(folder, ignore_errors=True)

    try:
        ws.db_path.unlink()
    except OSError:
        pass

    for folder in (ws.subjects, ws.conversations, ws.previews):
        folder.mkdir(parents=True, exist_ok=True)

    _bind(ws)
