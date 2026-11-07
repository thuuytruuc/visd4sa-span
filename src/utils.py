"""Shared helpers: device selection, seeding and run logging (spec §8)."""
import json
import os
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "reports" / "results"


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
    """HEAD, with a "-dirty" suffix when code or configs differ from it (generated reports/ are not counted)."""
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        changes = subprocess.check_output(["git", "status", "--porcelain", "--", ".", ":!reports"], cwd=ROOT, text=True)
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


def save_run(name: str, config: dict, metrics: dict) -> Path:
    """Write config + commit hash + metrics to reports/results/<name>.json."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    record = {
        "name": name,
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": git_commit(),
        "config": config,
        "metrics": metrics,
    }
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    return path
