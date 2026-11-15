"""Shared helpers: device selection, seeding, run logging (spec §8) and atomic file writes."""
import contextlib
import hashlib
import json
import os
import random
import shutil
import stat
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Iterator

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "reports" / "results"
_WINDOWS = os.name == "nt"  # module-level, so tests can exercise the Windows paths
EFFECTIVE_BATCH = 16  # spec §5.5: batch 16, or 8 x 2 accumulation on OOM


def get_device(allow_mps: bool = False) -> str:
    """Pick cuda, else cpu. The laptop runs PhoBERT on CPU (spec §5.7); MPS is opt-in, never for reported numbers."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if allow_mps and torch.backends.mps.is_available():
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        return "mps"
    return "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        from transformers import set_seed as hf_set_seed
    except ImportError:
        return
    torch.manual_seed(seed)
    hf_set_seed(seed)


def git_commit() -> str:
    """HEAD, with a "-dirty" suffix when code or configs differ from it (reports/ and .claude/ are not counted)."""
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        changes = subprocess.check_output(["git", "status", "--porcelain", "--", ".", ":!reports", ":!.claude"], cwd=ROOT, text=True)
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{head}-dirty" if changes.strip() else head


def check_real_run(commit: str, effective_batch: int, allow_dirty: bool = False) -> None:
    """Stop a real (non-debug) PhoBERT run before training if its results could not be traced or compared."""
    if commit.endswith("-dirty") and not allow_dirty:
        sys.exit("uncommitted code or config changes: commit them first, or pass --allow-dirty to archive the source "
                 "with the run, or results can't be traced to the code (--limit or --epochs for a debug run)")
    if effective_batch != EFFECTIVE_BATCH:
        sys.exit(f"effective batch is {effective_batch}, but spec §5.5 needs {EFFECTIVE_BATCH}: use batch 16, or --batch-size 8 --accumulation 2")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_sha256(path: str | Path) -> str:
    """One sha256 over every file in a directory, names and contents: a checkpoint's identity."""
    path = Path(path)
    h = hashlib.sha256()
    for p in sorted(q for q in path.rglob("*") if q.is_file()):
        h.update(f"{p.relative_to(path).as_posix()}\0{file_sha256(p)}\n".encode())
    return h.hexdigest()


def snapshot_source(root: Path = ROOT) -> str:
    """Copy the code, tests, configs and requirements to logs/source_snapshots/<sha256>/ and return the sha256.

    For a real run from a dirty tree (--allow-dirty): the results can be traced to the exact source without a commit.
    logs/ is not committed and pytest only collects tests/ (pytest.ini), so the copied tests never run.
    """
    files = sorted([*root.glob("src/**/*.py"), *root.glob("scripts/*.py"), *root.glob("tests/**/*.py"),
                    *root.glob("configs/**/*.yaml"), root / "requirements.txt"])
    manifest = {p.relative_to(root).as_posix(): file_sha256(p) for p in files}
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    snapshot = root / "logs" / "source_snapshots" / digest
    for p in files:
        target = snapshot / p.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(p, target)
        if file_sha256(target) != manifest[p.relative_to(root).as_posix()]:
            raise RuntimeError(f"source snapshot differs: {target}")
    (snapshot / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return digest


def grid_edges(selected: dict, grid: dict) -> list[str]:
    """Names of selected hyperparameters that sit on the min or max of a numeric grid axis (> 2 values)."""
    edges = []
    for name, value in selected.items():
        axis = grid.get(name)
        if not isinstance(value, (int, float)) or not isinstance(axis, list) or len(axis) < 3:
            continue
        numeric = [v for v in axis if isinstance(v, (int, float))]
        if value in (min(numeric), max(numeric)):
            edges.append(name)
    if edges:
        print(f"WARNING: selected {', '.join(f'{n}={selected[n]}' for n in edges)} is on the edge of the grid")
    return edges


def save_run(name: str, config: dict, metrics: dict, commit: str | None = None) -> Path:
    """Write config + commit hash + metrics to reports/results/<name>.json.

    A long run passes the `commit` it read before starting, because HEAD can move while it trains."""
    path = RESULTS_DIR / f"{name}.json"
    record = {
        "name": name,
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": commit or git_commit(),
        "config": config,
        "metrics": metrics,
    }
    with atomic_write(path) as f:
        f.write(json.dumps(record, ensure_ascii=False, indent=2))
    return path


def seed_run_problems(runs: list[dict], allow_mixed_commits: bool = False, require_gpu: bool = True) -> list[str]:
    """Why saved seed runs (save_run records) cannot share one mean ± std (spec §6); empty when they can.
    Evaluation runs pass `require_gpu=False`: they may run on any device, but they record it (device, fp16), and
    fp16 changes predictions slightly, so seeds evaluated on different devices are caught by the config check."""
    problems = []
    if len(runs) < 2:
        problems.append(f"a std needs at least 2 seeds, got {len(runs)}")
    configs = [{k: v for k, v in run["config"].items() if k not in ("seed", "checkpoint", "frozen")} for run in runs]
    for key in sorted({k for config in configs for k in config}):
        values = {repr(config.get(key)) for config in configs}
        if len(values) > 1:
            problems.append(f"{key} differs between seeds: {', '.join(sorted(values))}")
    if any(config.get("limit") is not None for config in configs):
        problems.append("a run used --limit (debug only)")
    if require_gpu and any(config.get("gpu") is None for config in configs):
        problems.append("a run was not trained on a GPU")
    commits = {run["commit"] for run in runs}
    if not allow_mixed_commits and (len(commits) > 1 or any(c.endswith("-dirty") for c in commits)):
        problems.append(f"not all trained from one clean commit: {', '.join(sorted(commits))}")
    return problems


@contextlib.contextmanager
def atomic_write(path: str | Path, binary: bool = False) -> Iterator[IO]:
    """Open `path` for writing so readers (the running web demo, another script) see the old file or the
    new one, never a partial one, even after a crash: the content goes to a temp file next to it, is synced
    to disk, then renamed over `path`. If the block raises, `path` is untouched.

    A symlink at `path` is written through, and an existing file keeps its permissions.
    """
    path = Path(path).resolve()  # the real file, so a symlink is kept and the replace stays on its filesystem
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")  # unique per call, even across threads
    try:
        # "x": exclusive; created with the usual umask permissions
        with open(tmp, "xb") if binary else open(tmp, "x", encoding="utf-8") as f:
            yield f
            f.flush()
            os.fsync(f.fileno())  # data on disk before the rename, so a crash can't leave an empty file
        if path.exists():
            shutil.copymode(path, tmp)
        _replace(tmp, path)
    finally:
        # Gone after a successful replace. On failure, never let cleanup hide the real error (a temp file
        # held open by antivirus on Windows, say). At worst a hidden, git-ignored *.tmp file stays behind.
        with contextlib.suppress(OSError):
            _unlink(tmp)


def _unlink(path: Path) -> None:
    """Delete a file, even a read-only one on Windows (copymode can make the temp file read-only)."""
    try:
        path.unlink()
    except PermissionError:
        if not _WINDOWS:
            raise
        path.chmod(stat.S_IWRITE)  # Windows refuses to delete read-only files; POSIX never needs this
        path.unlink()


def _replace(src: Path, dst: Path, attempts: int = 10) -> None:
    """os.replace, retried on Windows, where it fails while another process (the demo) has `dst` open."""
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if not _WINDOWS or attempt == attempts - 1:
                raise
            time.sleep(0.1)
