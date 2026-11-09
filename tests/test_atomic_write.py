"""atomic_write (via write_jsonl and directly): atomic replace, symlinks, permissions, temp file cleanup."""
import os
import stat
import time
from pathlib import Path
from types import SimpleNamespace

import joblib
import pytest

from src import utils
from src.data.validate import load_jsonl, write_jsonl
from src.utils import atomic_write


def test_write_jsonl_replaces_the_file_atomically(tmp_path):
    path = tmp_path / "test.jsonl"
    write_jsonl(path, [{"text": "old"}])
    with pytest.raises(TypeError):  # the writer fails after a record is already in the temp file...
        write_jsonl(path, [{"text": "new"}, {"text": object()}])
    assert load_jsonl(path) == [{"text": "old"}]  # ...and the old file is still whole
    assert [p.name for p in tmp_path.iterdir()] == ["test.jsonl"]  # with no temp file left behind


def test_write_jsonl_keeps_the_replace_error_and_cleans_up(tmp_path, monkeypatch):
    path = tmp_path / "test.jsonl"
    write_jsonl(path, [{"text": "old"}])
    path.chmod(0o444)  # copymode makes the temp file read-only too

    def locked(src, dst):
        raise PermissionError("locked by another process")

    monkeypatch.setattr(utils, "_replace", locked)  # the module's seam, not the process-wide os.replace
    with pytest.raises(PermissionError, match="locked by another process"):  # the real error, not the cleanup's
        write_jsonl(path, [{"text": "new"}])
    assert [p.name for p in tmp_path.iterdir()] == ["test.jsonl"]


class WindowsFile:
    """Deletes like Windows: a read-only file can't be unlinked until it is made writable."""

    def __init__(self):
        self.read_only, self.deleted = True, False

    def chmod(self, mode):
        self.read_only = not mode & stat.S_IWRITE

    def unlink(self):
        if self.read_only:
            raise PermissionError("Access is denied")
        self.deleted = True


def test_unlink_deletes_a_read_only_file_on_windows(monkeypatch):
    monkeypatch.setattr(utils, "_WINDOWS", True)
    f = WindowsFile()
    utils._unlink(f)
    assert f.deleted


def test_unlink_never_chmods_on_posix(monkeypatch):
    monkeypatch.setattr(utils, "_WINDOWS", False)
    f = WindowsFile()
    with pytest.raises(PermissionError):  # a real POSIX permission error is reported, not worked around
        utils._unlink(f)
    assert f.read_only


def test_write_jsonl_removes_only_stale_temp_files(tmp_path):
    path = tmp_path / "train.jsonl"
    stale, fresh = tmp_path / ".train.jsonl.dead.tmp", tmp_path / ".train.jsonl.live.tmp"
    other = tmp_path / ".dev.jsonl.dead.tmp"
    for p in (stale, fresh, other):
        p.write_text("partial")
    old = time.time() - 2 * 3600
    for p in (stale, other):
        os.utime(p, (old, old))
    write_jsonl(path, [{"text": "new"}])
    assert not stale.exists()  # left by a killed writer
    assert fresh.exists()  # may belong to a writer that is still running
    assert other.exists()  # another file's temp


def test_stale_temp_cleanup_leaves_symlinks_and_their_targets_alone(tmp_path):
    target = tmp_path / "config.yaml"
    target.write_text("keep")
    target.chmod(0o644)
    old = time.time() - 2 * 3600
    os.utime(target, (old, old))
    link = tmp_path / ".train.jsonl.evil.tmp"
    try:
        link.symlink_to(target)
    except OSError as err:  # Windows without Developer Mode or admin rights
        pytest.skip(f"cannot create symlinks here: {err}")
    if os.utime not in os.supports_follow_symlinks:
        pytest.skip("cannot age a symlink itself here")
    os.utime(link, (old, old), follow_symlinks=False)  # the link looks stale too: only its type protects it
    write_jsonl(tmp_path / "train.jsonl", [])
    assert link.is_symlink() and target.read_text() == "keep"
    assert os.name == "nt" or target.stat().st_mode & 0o777 == 0o644


def test_stale_temps_are_judged_by_the_folders_clock(tmp_path):
    """On network storage, file times come from the server: a local clock ahead of it must not make a
    running writer's temp file look stale."""
    path, live = tmp_path / "train.jsonl", tmp_path / ".train.jsonl.live.tmp"
    live.write_text("partial")
    utils._remove_stale_temps(path, now=live.stat().st_mtime + 60)  # the folder's "now": a minute later
    assert live.exists()
    utils._remove_stale_temps(path, now=live.stat().st_mtime + 2 * 3600)
    assert not live.exists()


def test_write_jsonl_writes_through_a_symlink(tmp_path):
    target = tmp_path / "shared" / "train.jsonl"
    write_jsonl(target, [{"text": "old"}])
    link = tmp_path / "train.jsonl"
    try:
        link.symlink_to(target)
    except OSError as err:  # Windows without Developer Mode or admin rights
        pytest.skip(f"cannot create symlinks here: {err}")
    write_jsonl(link, [{"text": "new"}])
    assert link.is_symlink() and load_jsonl(target) == [{"text": "new"}]


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_write_jsonl_keeps_permissions(tmp_path):
    path = tmp_path / "test.jsonl"
    write_jsonl(path, [{"text": "old"}])
    path.chmod(0o640)
    write_jsonl(path, [{"text": "new"}])
    assert path.stat().st_mode & 0o777 == 0o640
    fresh, reference = tmp_path / "fresh.jsonl", tmp_path / "reference.jsonl"
    write_jsonl(fresh, [])
    reference.write_text("")  # plain open("w"): the umask's permissions, read without changing the umask
    assert fresh.stat().st_mode & 0o777 == reference.stat().st_mode & 0o777  # not mkstemp's 0600


def test_write_jsonl_judges_staleness_by_the_folders_clock(tmp_path, monkeypatch):
    """write_jsonl itself must take "now" from the folder (its new temp file's timestamp), not the local clock:
    with the local clock far ahead, a running writer's fresh temp file still survives."""
    path, live = tmp_path / "train.jsonl", tmp_path / ".train.jsonl.live.tmp"
    live.write_text("partial")
    far_ahead = SimpleNamespace(time=lambda: live.stat().st_mtime + 10 * 3600, sleep=time.sleep)
    monkeypatch.setattr(utils, "time", far_ahead)  # utils' own name for the module, not the global time module
    write_jsonl(path, [{"text": "new"}])
    assert live.exists()


def test_cleanup_failure_does_not_hide_the_real_error(tmp_path, monkeypatch):
    def locked(src, dst):
        raise PermissionError("target locked")

    def held_open(path):  # e.g. antivirus scanning the temp file on Windows
        raise PermissionError("temp file in use")

    monkeypatch.setattr(utils, "_replace", locked)
    monkeypatch.setattr(utils, "_unlink", held_open)
    with pytest.raises(PermissionError, match="target locked"):
        write_jsonl(tmp_path / "test.jsonl", [{"text": "new"}])


def test_atomic_write_binary_and_failed_block(tmp_path):
    path = tmp_path / "lr.joblib"
    with atomic_write(path, binary=True) as f:
        f.write(b"old model")
    with pytest.raises(RuntimeError):
        with atomic_write(path, binary=True) as f:
            f.write(b"half a ne")
            raise RuntimeError("training crashed mid-save")
    assert path.read_bytes() == b"old model"
    assert [p.name for p in tmp_path.iterdir()] == ["lr.joblib"]


def test_linear_save_round_trips(tmp_path):
    from src.models import linear

    model = linear.make_majority().fit([("BATTERY", "pin trâu"), ("CAMERA", "mờ")] * 2, ["POSITIVE"] * 4)
    path = tmp_path / "lr.joblib"
    linear.save(model, path)
    assert list(linear.load(path).predict([("SCREEN", "đẹp")])) == ["POSITIVE"]


def test_linear_save_crash_keeps_the_old_checkpoint(tmp_path, monkeypatch):
    from src.models import linear

    path = tmp_path / "lr.joblib"
    model = linear.make_majority().fit([("BATTERY", "pin trâu"), ("CAMERA", "mờ")] * 2, ["POSITIVE"] * 4)
    linear.save(model, path)
    before = path.read_bytes()

    def crash(obj, target):  # retraining dies after writing part of the new checkpoint
        if hasattr(target, "write"):
            target.write(b"half a pickle")
        else:
            Path(target).write_bytes(b"half a pickle")
        raise MemoryError("killed mid-save")

    monkeypatch.setattr(linear, "joblib", SimpleNamespace(dump=crash, load=joblib.load))  # linear's own name only
    with pytest.raises(MemoryError):
        linear.save(model, path)
    assert path.read_bytes() == before  # the demo can still load the old model
