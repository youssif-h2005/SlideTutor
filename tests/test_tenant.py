"""Tests for per-visitor workspaces (tenant).

Run directly: python tests/test_tenant.py
"""

import json
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from reportlab.pdfgen import canvas

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import backup, chat_store, library, seed, slides, store, tenant  # noqa: E402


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
    """Isolated visitor root + repo data folder with one Physics PDF."""

    td = tempfile.TemporaryDirectory()
    tp = Path(td.name)

    tenant.ROOT = tp / "visitors"
    tenant.TEMPLATE_DIR = tp / "_template"
    tenant._last_prune = 0.0

    repo = tp / "data"
    (repo / "Physics").mkdir(parents=True)
    _make_pdf(
        repo / "Physics" / "lecture1.pdf",
        "Newton laws of motion describe forces and acceleration clearly.",
    )
    seed.REPO_DATA_DIR = repo

    return td, tp, repo


def _raises_tenant(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except tenant.TenantError:
        return True
    return False


def _raises_library(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except library.LibraryError:
        return True
    return False


def test_ids():
    a = tenant.new_id()
    assert tenant.is_valid_id(a), a
    assert len(a) == 32
    assert not tenant.is_valid_id("")
    assert not tenant.is_valid_id(None)
    assert not tenant.is_valid_id("../etc/passwd")
    assert not tenant.is_valid_id("A" * 32)
    assert _raises_tenant(tenant.workspace, "nope")
    print("ids ok")


def test_activate_points_every_module():
    td, tp, _ = _env()
    with td:
        ws = tenant.activate(tenant.new_id())
        assert ws.is_new is True
        assert ws.root == tenant.ROOT / ws.id
        assert library.data_dir() == ws.root / "subjects"
        assert store.db_path() == ws.root / "study.db"
        assert chat_store.conv_dir() == ws.root / "conversations"
        assert slides.previews_dir() == ws.root / "previews"
        assert backup.user_data_dir() == ws.root
        assert ws.db_path.is_file()
        assert ws.marker.is_file()

        # The database in this folder really works.
        store.set_setting("", "hello", "world")
        assert store.get_setting("", "hello") == "world"

        # Activating again is not "new" and keeps the same paths.
        again = tenant.activate(ws.id)
        assert again.is_new is False
        assert store.get_setting("", "hello") == "world"
    print("activate ok")


def test_two_visitors_are_isolated():
    td, tp, _ = _env()
    with td:
        a = tenant.activate(tenant.new_id())
        slug_a = library.create_subject("Physics")
        library.add_pdf(slug_a, "lecture1.pdf", (tp / "data" / "Physics" / "lecture1.pdf").read_bytes(), _fake_encode)

        b = tenant.activate(tenant.new_id())
        assert library.list_subjects() == []
        slug_b = library.create_subject("Maths")

        # Back to the first visitor: own subject only, intact.
        tenant.activate(a.id)
        names = [s["name"] for s in library.list_subjects()]
        assert names == ["Physics"], names
        assert len(library.list_files(slug_a)) == 1

        # Deleting in A never touches B.
        library.delete_subject(slug_a)
        tenant.activate(b.id)
        assert [s["name"] for s in library.list_subjects()] == ["Maths"]
        assert library.list_files(slug_b) == []
    print("isolation ok")


def test_caps():
    td, tp, _ = _env()
    with td:
        ws = tenant.activate(tenant.new_id())
        slug = library.create_subject("Physics")
        data = (tp / "data" / "Physics" / "lecture1.pdf").read_bytes()

        old_mb = library.MAX_LIBRARY_MB
        try:
            library.MAX_LIBRARY_MB = 0
            assert _raises_library(
                library.add_pdf, slug, "lecture1.pdf", data, _fake_encode
            ), "a full library must refuse the upload"
            assert library.list_files(slug) == []
        finally:
            library.MAX_LIBRARY_MB = old_mb

        old_n = library.MAX_SUBJECTS
        try:
            library.MAX_SUBJECTS = 1
            assert _raises_library(library.create_subject, "Chemistry")
        finally:
            library.MAX_SUBJECTS = old_n

        assert library.usage_bytes() >= 0
        assert tenant.usage(ws) >= library.usage_bytes()
    print("caps ok")


def test_repair_quarantines_a_half_written_subject():
    td, tp, _ = _env()
    with td:
        ws = tenant.activate(tenant.new_id())
        good = library.create_subject("Physics")
        broken = library.create_subject("Chemistry")
        library.add_pdf(
            broken,
            "lecture1.pdf",
            (tp / "data" / "Physics" / "lecture1.pdf").read_bytes(),
            _fake_encode,
        )
        # An interrupted write: index gone, meta still there.
        (ws.subjects / broken / "embeddings.npy").unlink()
        (ws.subjects / good / "junk.json.tmp").write_text("x", encoding="utf-8")

        again = tenant.activate(ws.id)

        assert [s["name"] for s in library.list_subjects()] == ["Physics"]
        assert tenant.quarantined(again) == ["Chemistry"], tenant.quarantined(again)
        assert not list(ws.subjects.rglob("*.tmp"))

        # A folder with no meta.json at all is set aside too (named by folder).
        half = library.create_subject("Biology")
        (ws.subjects / half / "meta.json").unlink()
        tenant.activate(ws.id)
        assert [s["name"] for s in library.list_subjects()] == ["Physics"]
        assert "biology" in tenant.quarantined(ws)
    print("repair ok")


def test_sample_lecture_is_copied_to_each_new_visitor():
    td, tp, _ = _env()
    with td:
        a = tenant.activate(tenant.new_id())
        assert tenant.install_sample(a) is False       # nothing built yet
        reports = seed.sync(_fake_encode)
        assert [r["kind"] for r in reports] == ["ok"], reports
        tenant.save_sample(a)
        assert (tenant.TEMPLATE_DIR / "physics" / "embeddings.npy").is_file()

        b = tenant.activate(tenant.new_id())
        assert tenant.install_sample(b) is True
        subs = library.list_subjects()
        assert [s["name"] for s in subs] == ["Physics"], subs
        assert subs[0]["n_chunks"] > 0
        assert seed.sync(_fake_encode) == []           # already indexed

        # A returning visitor is never given the sample again.
        assert tenant.install_sample(tenant.activate(b.id)) is False
    print("sample ok")


def test_removing_the_sample_is_per_visitor():
    td, tp, _ = _env()
    with td:
        a = tenant.activate(tenant.new_id())
        seed.sync(_fake_encode)
        tenant.save_sample(a)

        b = tenant.activate(tenant.new_id())
        tenant.install_sample(b)
        seed.mark_subject_removed("Physics")
        library.delete_subject("physics")
        assert library.list_subjects() == []
        assert seed.sync(_fake_encode) == []           # stays removed for B

        # A still has it, and a brand-new visitor still starts with it.
        tenant.activate(a.id)
        assert [s["name"] for s in library.list_subjects()] == ["Physics"]

        c = tenant.activate(tenant.new_id())
        assert tenant.install_sample(c) is True
        assert [s["name"] for s in library.list_subjects()] == ["Physics"]
    print("sample-removal ok")


def _stamp(ws, when):
    data = json.loads(ws.marker.read_text(encoding="utf-8"))
    data["last_seen"] = when
    ws.marker.write_text(json.dumps(data), encoding="utf-8")


def test_prune_keeps_the_disk_bounded():
    td, tp, _ = _env()
    with td:
        old_n = tenant.MAX_VISITORS
        try:
            tenant.MAX_VISITORS = 2

            a = tenant.activate(tenant.new_id())
            _stamp(a, "2020-01-01 00:00:00")
            b = tenant.activate(tenant.new_id())
            _stamp(b, "2020-01-02 00:00:00")
            c = tenant.activate(tenant.new_id())
            _stamp(c, "2020-01-03 00:00:00")

            removed = tenant.prune(keep=c.id, force=True)
            assert removed == [a.id], removed
            assert not a.root.exists()
            assert b.root.exists() and c.root.exists()
        finally:
            tenant.MAX_VISITORS = old_n
    print("prune ok")


def test_threads_keep_their_own_workspace():
    """Two sessions run in two threads in one process: they must not mix."""

    td, tp, _ = _env()
    with td:
        a = tenant.activate(tenant.new_id())
        library.create_subject("Alpha")
        b = tenant.activate(tenant.new_id())
        library.create_subject("Beta")

        errors = []

        def work(visitor_id, mine):
            try:
                for _ in range(30):
                    tenant.activate(visitor_id)
                    names = [s["name"] for s in library.list_subjects()]
                    if names != [mine]:
                        errors.append(f"{mine} saw {names}")
                        return
                    time.sleep(0.005)
            except Exception as e:                      # noqa: BLE001
                errors.append(repr(e))

        threads = [
            threading.Thread(target=work, args=(a.id, "Alpha")),
            threading.Thread(target=work, args=(b.id, "Beta")),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, errors[:3]
    print("threads ok")


def test_reset_empties_one_space_only():
    td, tp, _ = _env()
    with td:
        a = tenant.activate(tenant.new_id())
        library.create_subject("Physics")
        b = tenant.activate(tenant.new_id())
        library.create_subject("Maths")

        tenant.activate(a.id)
        tenant.reset(tenant.workspace(a.id))
        assert library.list_subjects() == []
        assert not (a.root / "study.db").exists()
        assert (a.subjects).is_dir()

        tenant.activate(b.id)
        assert [s["name"] for s in library.list_subjects()] == ["Maths"]
    print("reset ok")


if __name__ == "__main__":
    test_ids()
    test_activate_points_every_module()
    test_two_visitors_are_isolated()
    test_caps()
    test_repair_quarantines_a_half_written_subject()
    test_sample_lecture_is_copied_to_each_new_visitor()
    test_removing_the_sample_is_per_visitor()
    test_prune_keeps_the_disk_bounded()
    test_threads_keep_their_own_workspace()
    test_reset_empties_one_space_only()
    print("all tenant tests passed")
