"""One-click backup and restore of the whole workspace as a single zip.

Everything the student saves lives under ``user_data/``: subjects (PDFs +
search index), progress and settings (study.db) and chat history
(conversations/). A zip of that folder is a full backup; restoring it
brings the workspace back exactly, even after a free-hosting restart
wiped the disk.

This module does not import Streamlit, so it can be tested on its own.
"""

import io
import json
import shutil
import time
import zipfile
from pathlib import Path

from core import context

BASE_DIR = Path(__file__).resolve().parent.parent
USER_DATA_DIR = BASE_DIR / "user_data"   # default, when no visitor is set


def user_data_dir():
    """The workspace of the visitor this thread is serving."""

    return context.get_root() or USER_DATA_DIR

MAX_BACKUP_MB = 200          # refuse to restore absurd uploads
_SKIP_NAMES = {"__pycache__"}


class BackupError(Exception):
    """A problem the student can understand (shown as-is in the app)."""


def export_zip(root=None):
    """Zip the whole workspace folder and return the bytes."""

    src = Path(root) if root else user_data_dir()

    buf = io.BytesIO()

    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        if src.is_dir():
            for path in sorted(src.rglob("*")):
                if not path.is_file():
                    continue
                if _SKIP_NAMES & set(path.parts):
                    continue
                zf.write(path, path.relative_to(src))

    data = buf.getvalue()

    if not data:
        raise BackupError("There is nothing to back up yet.")

    return data


def _validate(zf):
    """Check a backup zip before touching the workspace. Returns file names."""

    names = []

    for info in zf.infolist():
        name = info.filename

        if info.is_dir():
            continue

        # Never let a zip write outside the workspace folder.
        p = Path(name)
        if p.is_absolute() or ".." in p.parts:
            raise BackupError("This backup file is not safe to restore.")

        names.append(name)

    if not names:
        raise BackupError("This zip is empty. It is not a backup.")

    # Every subject folder must carry a readable meta.json + chunks.json.
    metas = [n for n in names if n.startswith("subjects/") and n.endswith("/meta.json")]

    for meta_name in metas:
        folder = meta_name.rsplit("/", 1)[0]
        if f"{folder}/chunks.json" not in names:
            raise BackupError("This backup is damaged (a subject is missing data).")
        try:
            json.loads(zf.read(meta_name))
            json.loads(zf.read(f"{folder}/chunks.json"))
        except (ValueError, KeyError):
            raise BackupError("This backup is damaged (unreadable subject data).")

    return names


def import_zip(data, root=None):
    """Replace the workspace with the contents of a backup zip.

    The current workspace is kept until the new one is fully in place,
    so a failed restore never leaves a half-restored mess.

    Returns {"files": n, "subjects": n}.
    """

    dest = Path(root) if root else user_data_dir()

    if len(data) > MAX_BACKUP_MB * 1024 * 1024:
        raise BackupError(f"This backup is bigger than {MAX_BACKUP_MB} MB.")

    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise BackupError("This file is not a valid backup zip.")

    with zf:
        names = _validate(zf)

        staging = dest.with_name(dest.name + ".restore-tmp")
        backup = dest.with_name(dest.name + ".before-restore")

        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(backup, ignore_errors=True)

        try:
            staging.mkdir(parents=True)
            zf.extractall(staging)

            if dest.exists():
                dest.rename(backup)
            staging.rename(dest)

        except Exception:
            # Roll back: never leave the workspace missing.
            shutil.rmtree(staging, ignore_errors=True)
            if backup.exists() and not dest.exists():
                backup.rename(dest)
            raise BackupError("Could not restore this backup. Nothing was changed.")

        shutil.rmtree(backup, ignore_errors=True)

    subjects = len([n for n in names if n.startswith("subjects/") and n.endswith("/meta.json")])

    return {"files": len(names), "subjects": subjects}


def backup_filename():
    return "study-backup-" + time.strftime("%Y%m%d-%H%M") + ".zip"
