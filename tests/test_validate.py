"""write_jsonl: atomic replace, symlinks, permissions and temp file cleanup."""
import os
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
    path.chmod(0o444)  # copymode makes the temp file read-only too (on Windows, unlink would then fail)

    def locked(src, dst):
        raise PermissionError("locked by another process")

    monkeypatch.setattr(validate.os, "replace", locked)
    with pytest.raises(PermissionError, match="locked by another process"):  # the real error, not the cleanup's
        write_jsonl(path, [{"text": "new"}])
    assert [p.name for p in tmp_path.iterdir()] == ["test.jsonl"]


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
