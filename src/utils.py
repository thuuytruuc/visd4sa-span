"""Shared helpers: device selection, seeding, run logging (spec §8) and atomic file writes."""
import contextlib
import json
import os
import random
import shutil
import stat
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Iterator

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "reports" / "results"
_WINDOWS = os.name == "nt"  # module-level, so tests can exercise the Windows paths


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


def seed_run_problems(runs: list[dict], allow_mixed_commits: bool = False) -> list[str]:
    """Why saved seed runs (save_run records) cannot share one mean ± std (spec §6); empty when they can."""
    problems = []
    if len(runs) < 2:
        problems.append(f"a std needs at least 2 seeds, got {len(runs)}")
    configs = [{k: v for k, v in run["config"].items() if k not in ("seed", "checkpoint")} for run in runs]
    for key in sorted({k for config in configs for k in config}):
        values = {repr(config.get(key)) for config in configs}
        if len(values) > 1:
            problems.append(f"{key} differs between seeds: {', '.join(sorted(values))}")
    if any(config.get("limit") is not None for config in configs):
        problems.append("a run used --limit (debug only)")
    if any(config.get("gpu") is None for config in configs):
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
