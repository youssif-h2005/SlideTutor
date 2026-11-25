"""Tests for repo-data auto-indexing (seed) and backup/restore (backup).

Run directly: python tests/test_seed_backup.py
"""

import io
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from reportlab.pdfgen import canvas

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import backup, library, seed, store  # noqa: E402


def _make_pdf(path, text):
    c = canvas.Canvas(str(path))
    c.drawString(72, 720, text)
    c.save()


def _fake_encode(texts):
    # Deterministic stand-in for the real embedding model.
    return np.array(
        [[len(t) % 7, len(t) % 13, 1.0, 0.5] for t in texts], dtype=np.float32
    )


def _env():
    """Isolated workspace + a repo data folder with one Physics PDF."""
    td = tempfile.TemporaryDirectory()
    tp = Path(td.name)
    data_root = tp / "user_data"
    library.DATA_DIR = data_root / "subjects"
    store.DB_PATH = data_root / "study.db"
    repo = tp / "data"
    (repo / "Physics").mkdir(parents=True)
    _make_pdf(
        repo / "Physics" / "lecture1.pdf",
        "Newton laws of motion describe forces and acceleration clearly.",
    )
    return td, repo, data_root


def _raises(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except backup.BackupError:
        return True
    return False


def test_sync_indexes_repo_pdfs_once():
    td, repo, _ = _env()
    with td:
        reports = seed.sync(_fake_encode, repo_dir=repo)
        assert [r["kind"] for r in reports] == ["ok"], reports

        subjects = library.list_subjects()
        assert len(subjects) == 1
        assert subjects[0]["name"] == "Physics"
        assert subjects[0]["n_chunks"] > 0

        # Second run: everything already indexed, nothing to do.
        assert seed.sync(_fake_encode, repo_dir=repo) == []
    print("sync-once ok")


def test_sync_respects_removed_files_and_subjects():
    td, repo, _ = _env()
    with td:
        seed.sync(_fake_encode, repo_dir=repo)
        slug = library.list_subjects()[0]["slug"]

        # Student removes the file in the app: sync must not bring it back.
        library.remove_file(slug, "lecture1.pdf")
        seed.mark_file_removed(slug, "lecture1.pdf")
        assert seed.sync(_fake_encode, repo_dir=repo) == []
        assert library.list_files(slug) == []

        # Student deletes a repo subject: sync must not recreate it.
        library.add_pdf(slug, "lecture1.pdf",
                        (repo / "Physics" / "lecture1.pdf").read_bytes(),
                        _fake_encode)
        seed.mark_subject_removed("Physics")
        library.delete_subject(slug)
        assert seed.sync(_fake_encode, repo_dir=repo) == []
        assert library.list_subjects() == []
    print("sync-respects-removals ok")


def test_backup_roundtrip_restores_subjects():
    td, repo, data_root = _env()
    with td:
        seed.sync(_fake_encode, repo_dir=repo)
        before = library.list_subjects()
        assert before

        blob = backup.export_zip(root=data_root)
        assert zipfile.is_zipfile(io.BytesIO(blob))

        # Disaster: the disk is wiped (free hosting restart).
        library.delete_subject(before[0]["slug"])
        assert library.list_subjects() == []

        summary = backup.import_zip(blob, root=data_root)
        assert summary["subjects"] == 1

        after = library.list_subjects()
        assert [s["name"] for s in after] == [s["name"] for s in before]
        assert after[0]["n_chunks"] == before[0]["n_chunks"]
    print("backup-roundtrip ok")


def test_backup_rejects_bad_input():
    td, _, data_root = _env()
    with td:
        assert _raises(backup.import_zip, b"not a zip at all", root=data_root)

        # A zip that would escape the workspace folder is refused.
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("../evil.txt", "x")
        assert _raises(backup.import_zip, buf.getvalue(), root=data_root)

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w"):
            pass
        assert _raises(backup.import_zip, buf.getvalue(), root=data_root)
    print("backup-rejects-bad-input ok")


if __name__ == "__main__":
    test_sync_indexes_repo_pdfs_once()
    test_sync_respects_removed_files_and_subjects()
    test_backup_roundtrip_restores_subjects()
    test_backup_rejects_bad_input()
    print("all seed/backup tests passed")
