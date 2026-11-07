"""write_jsonl: atomic replace, symlinks, permissions and temp file cleanup."""
import os
import stat
import time

import pytest

from src.data import validate
from src.data.validate import load_jsonl, write_jsonl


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

    monkeypatch.setattr(validate, "_replace", locked)  # the module's seam, not the process-wide os.replace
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
    monkeypatch.setattr(validate, "_WINDOWS", True)
    f = WindowsFile()
    validate._unlink(f)
    assert f.deleted


def test_unlink_never_chmods_on_posix(monkeypatch):
    monkeypatch.setattr(validate, "_WINDOWS", False)
    f = WindowsFile()
    with pytest.raises(PermissionError):  # a real POSIX permission error is reported, not worked around
        validate._unlink(f)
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
    validate._remove_stale_temps(path, now=live.stat().st_mtime + 60)  # the folder's "now": a minute later
    assert live.exists()
    validate._remove_stale_temps(path, now=live.stat().st_mtime + 2 * 3600)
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
