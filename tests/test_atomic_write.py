"""atomic_write (via write_jsonl and directly): atomic replace, symlinks, permissions, temp file cleanup."""
import importlib.util
import os
import stat
import subprocess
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


def _locked(src, dst):
    raise PermissionError("target locked")


def test_save_run_keeps_the_old_results_if_the_write_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "RESULTS_DIR", tmp_path / "results")  # not created yet: atomic_write makes it
    monkeypatch.setattr(utils, "git_commit", lambda: "abc")
    path = utils.save_run("e1", {}, {"f1": 0.5})
    before = path.read_bytes()
    monkeypatch.setattr(utils, "_replace", _locked)
    with pytest.raises(PermissionError, match="target locked"):
        utils.save_run("e1", {}, {"f1": 0.9})
    assert path.read_bytes() == before


def test_git_commit_ignores_tool_settings_but_not_new_code(tmp_path, monkeypatch):
    def git(*args):
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", *identity, *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    (tmp_path / "a.py").write_text("")
    git("add", ".")
    git("commit", "-m", "first")
    monkeypatch.setattr(utils, "ROOT", tmp_path)
    assert not utils.git_commit().endswith("-dirty")
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / "launch.json").write_text("{}")
    assert not utils.git_commit().endswith("-dirty")
    (tmp_path / "new.py").write_text("")
    assert utils.git_commit().endswith("-dirty")


class InlinePool:
    """ProcessPoolExecutor's interface, run in this process."""

    def __init__(self, max_workers):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    map = staticmethod(map)


def test_train_stage1_replaces_the_crf_model_atomically(tmp_path, monkeypatch):
    from src.models.crf import CRFTagger

    script = Path(__file__).resolve().parents[1] / "scripts" / "04_train_stage1.py"
    spec = importlib.util.spec_from_file_location("train_stage1", script)
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)

    def train_one(c1, c2, max_iter, limit, model_path):
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        Path(model_path).write_bytes(b"new model")
        return {"c1": c1, "c2": c2, "seconds": 0, "model_path": str(Path(model_path).relative_to(tmp_path)),
                "exact_micro_f1": 0.5, "exact_macro_f1": 0.5, "partial_micro_f1": 0.5}

    class Copied(Exception):
        pass

    def stop_after_the_copy(path):
        raise Copied

    monkeypatch.setattr(train, "ROOT", tmp_path)
    monkeypatch.setattr(train, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(train, "ProcessPoolExecutor", InlinePool)
    monkeypatch.setattr(train, "train_one", train_one)
    monkeypatch.setattr(CRFTagger, "load", stop_after_the_copy)
    config, args = {"c1": [0.1], "c2": [0.1], "max_iter": 1}, SimpleNamespace(limit=None, jobs=1, name=None)
    out_path = tmp_path / "checkpoints" / "crf.crfsuite"
    out_path.parent.mkdir()
    out_path.write_bytes(b"old model")

    with monkeypatch.context() as m:
        m.setattr(utils, "_replace", _locked)
        with pytest.raises(PermissionError, match="target locked"):
            train.run_crf(config, args)
    assert out_path.read_bytes() == b"old model"  # the running demo can still load it

    with pytest.raises(Copied):
        train.run_crf(config, args)
    assert out_path.read_bytes() == b"new model"
