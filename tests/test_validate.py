"""write_jsonl: atomic replace, symlinks and permissions."""
import os

import pytest

from src.data.validate import load_jsonl, write_jsonl


def test_write_jsonl_replaces_the_file_atomically(tmp_path):
    path = tmp_path / "test.jsonl"
    write_jsonl(path, [{"text": "old"}])
    with pytest.raises(TypeError):  # the writer fails after a record is already in the temp file...
        write_jsonl(path, [{"text": "new"}, {"text": object()}])
    assert load_jsonl(path) == [{"text": "old"}]  # ...and the old file is still whole
    assert [p.name for p in tmp_path.iterdir()] == ["test.jsonl"]  # with no temp file left behind


def test_write_jsonl_writes_through_a_symlink(tmp_path):
    target = tmp_path / "shared" / "train.jsonl"
    write_jsonl(target, [{"text": "old"}])
    link = tmp_path / "train.jsonl"
    link.symlink_to(target)
    write_jsonl(link, [{"text": "new"}])
    assert link.is_symlink() and load_jsonl(target) == [{"text": "new"}]


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_write_jsonl_keeps_permissions(tmp_path):
    path = tmp_path / "test.jsonl"
    write_jsonl(path, [{"text": "old"}])
    path.chmod(0o640)
    write_jsonl(path, [{"text": "new"}])
    assert path.stat().st_mode & 0o777 == 0o640
    fresh = tmp_path / "fresh.jsonl"
    write_jsonl(fresh, [])
    umask = os.umask(0)
    os.umask(umask)
    assert fresh.stat().st_mode & 0o777 == 0o666 & ~umask  # like open("w"), not mkstemp's 0600
