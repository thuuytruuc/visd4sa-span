"""Verify published E1 provenance with the Python standard library, without training.

Run from any directory: python reports/reproducibility/verify_e1.py
Git checkout may convert CRLF/LF; historical bytes are reconstructed only in memory.
Dataset and checkpoint hashes are checked only with --check-local-files.
"""
import argparse
import hashlib
import json
import math
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def verify_text(path, entry):
    canonical = path.read_bytes().replace(b"\r\n", b"\n")
    require(sha256(canonical) == entry["sha256_lf"], f"Content differs: {path}")
    historical = canonical.replace(b"\n", b"\r\n") if entry["historical_newlines"] == "CRLF" else canonical
    require(sha256(historical) == entry["sha256_original_bytes"], f"Historical bytes differ: {path}")
    blob = hashlib.sha1(b"blob " + str(len(canonical)).encode() + b"\0" + canonical).hexdigest()
    require(blob == entry["git_blob_sha1"], f"Git blob differs: {path}")
    return sha256(historical)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-local-files", action="store_true", help="also require the original data/checkpoints")
    args = parser.parse_args()
    provenance = json.loads((ROOT / "reports/e1_source_provenance.json").read_text(encoding="utf-8"))
    original = {path: verify_text(ROOT / path, entry) for path, entry in provenance["source_files"].items()}
    digest = sha256(json.dumps(original, sort_keys=True).encode())
    require(digest == provenance["historical_source_sha256"], "Historical aggregate digest differs")
    # The Git tree transports normalized LF bytes; compare every historical source blob.
    tree = subprocess.check_output(["git", "ls-tree", "-r", provenance["source_commit"]], cwd=ROOT, text=True)
    git_blobs = {line.split("\t", 1)[1]: line.split("\t", 1)[0].split()[2] for line in tree.splitlines()}
    for path, entry in provenance["source_files"].items():
        require(git_blobs.get(path) == entry["git_blob_sha1"], f"Source commit differs: {path}")
    for path, entry in provenance["immutable_artifacts"].items():
        verify_text(ROOT / path, entry)
    runs = [json.loads((ROOT / f"reports/results/e1_phobert_dev_{seed}.json").read_text(encoding="utf-8"))
            for seed in provenance["seeds"]]
    comparable = []
    for seed, run in zip(provenance["seeds"], runs):
        cfg, metrics = run["config"], run["metrics"]
        require(run["commit"] == provenance["historical_training_commit"], "Historical commit was rewritten")
        require(cfg["source_sha256"] == digest and cfg["seed"] == seed, "Run provenance differs")
        require(cfg["epochs"] == 8 and cfg["limit"] is None, "Historical training scope differs")
        require(cfg["device"] == "cuda" and cfg["fp16_used"] is True, "Historical device/precision differs")
        comparable.append({k: v for k, v in cfg.items() if k not in ("seed", "checkpoint")})
        history = metrics["history"]
        require([h["epoch"] for h in history] == list(range(1, 9)), "Epoch history incomplete")
        require(all(math.isfinite(h["train_loss"]) for h in history), "Non-finite loss")
        best = max(history, key=lambda h: h["exact_micro_f1"])
        require(metrics["best_epoch"] == best["epoch"], "Selected epoch differs from history")
        require(metrics["dev"]["infer"]["exact"]["micro"]["f1"] == best["exact_micro_f1"], "Selected F1 differs")
    require(all(c == comparable[0] for c in comparable), "Seed settings are not comparable")
    summary = json.loads((ROOT / "reports/results/e1_phobert_dev.json").read_text(encoding="utf-8"))
    for mode in ("exact", "partial"):
        keys = ("precision", "recall", "f1") if mode == "exact" else ("f1",)
        for key in keys:
            name = f"{mode} micro " + {"precision": "P", "recall": "R", "f1": "F1"}[key]
            values = [r["metrics"]["dev"]["infer"][mode]["micro"][key] for r in runs]
            stored = summary["metrics"]["summary"][name]
            require(abs(stored["mean"] - statistics.mean(values)) < 1e-12, f"Mean differs: {name}")
            require(abs(stored["std"] - statistics.stdev(values)) < 1e-12, f"Sample std differs: {name}")
        values = [r["metrics"]["dev"]["infer"][mode]["macro_f1"] for r in runs]
        stored = summary["metrics"]["summary"][f"{mode} macro F1"]
        require(abs(stored["mean"] - statistics.mean(values)) < 1e-12, f"Mean differs: {mode} macro")
        require(abs(stored["std"] - statistics.stdev(values)) < 1e-12, f"Sample std differs: {mode} macro")
    if args.check_local_files:
        expected = dict(provenance["dataset_sha256"])
        for checkpoint in provenance["checkpoints"].values():
            expected.update({f"{checkpoint['path']}/{name}": entry["sha256"]
                             for name, entry in checkpoint["files"].items()})
        for name, expected_hash in expected.items():
            digest_file = hashlib.sha256()
            with (ROOT / name).open("rb") as f:
                for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                    digest_file.update(chunk)
            require(digest_file.hexdigest() == expected_hash, f"Local file changed: {name}")
    print(f"PASS: {len(original)} source files, historical digest {digest}")
    print(f"PASS: source commit {provenance['source_commit']}; immutable E1 results and sample statistics")
    print("PASS: local data/checkpoint hashes" if args.check_local_files else "Local data/checkpoints not required or evaluated")
    print("No training, model inference or test-set evaluation executed")


if __name__ == "__main__":
    main()
