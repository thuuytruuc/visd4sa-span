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


def get_device() -> str:
    """Pick cuda, then mps, then cpu. MPS is for debugging and the demo only."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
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
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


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
