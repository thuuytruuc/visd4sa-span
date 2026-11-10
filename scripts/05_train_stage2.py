"""Train stage 2 (polarity per span): majority baseline, LR + TF-IDF (SYS-ML) or PhoBERT (SYS-DL). Spec §5.5.

Trains on gold train spans and scores on gold dev spans (E2). For LR, every C x class_weight
config of the grid is scored; the best by dev macro-F1 is saved. NEUTRAL recall is recorded for
every config, since the class_weight half of the grid is also E6. The TF-IDF features are fit once
and shared by every config; only the classifier changes. Each LR row records its iteration count
and whether it converged, and the run records which selected values sit on the edge of the grid.

Writes checkpoints/{majority,lr}.joblib and reports/results/e2_{model}_dev.json.

PhoBERT: one run per `--seed`, on the same gold train spans. Each epoch is scored on gold dev spans and the
best by dev macro-F1 is kept in checkpoints/phobert_seq_seed<seed>/; results go to
reports/results/e2_phobert_dev_<seed>.json. `--summarize` then writes the E2 mean ± std table.
"""
import argparse
import gc
import json
import statistics
import sys
import time
import warnings
from itertools import product
from pathlib import Path

import yaml
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.validate import load_jsonl  # noqa: E402
from src.eval.confusion import polarity_confusion  # noqa: E402
from src.eval.span_metrics import polarity_scores  # noqa: E402
from src.eval.tables import percent, write_table  # noqa: E402
from src.features.tfidf import make_features, span_inputs  # noqa: E402
from src.models import linear  # noqa: E402
from src.utils import (  # noqa: E402
    RESULTS_DIR, ROOT, check_real_run, dir_sha256, get_device, git_commit, grid_edges, save_run, seed_run_problems,
    set_seed, snapshot_source,
)

PROCESSED = ROOT / "data" / "processed"
CHECKPOINTS = ROOT / "checkpoints"
TABLES = ROOT / "reports" / "tables"


def span_dataset(records: list[dict]) -> tuple[list[tuple[str, str]], list[str]]:
    X, y = [], []
    for rec in records:
        X.extend(span_inputs(rec["text"], rec["spans"]))
        y.extend(label.split("#")[1] for *_, label in rec["spans"])
    return X, y


def score(model, X, y) -> dict:
    pred = list(model.predict(X))
    labels, matrix = polarity_confusion(y, pred)
    return {**polarity_scores(y, pred), "confusion": {"labels": labels, "matrix": matrix}}


def summary(params: dict, s: dict, clf) -> dict:
    row = {
        **params, "accuracy": s["accuracy"], "macro_f1": s["macro_f1"],
        "neutral_recall": s["per_class"]["NEUTRAL"]["recall"], "neutral_f1": s["per_class"]["NEUTRAL"]["f1"],
    }
    if hasattr(clf, "n_iter_"):
        n_iter = int(max(clf.n_iter_))
        row.update(n_iter=n_iter, converged=n_iter < clf.max_iter)
    return row


def gold_pairs(records: list[dict]) -> tuple[list[tuple[str, str]], list[str]]:
    """PhoBERT inputs and polarities for the gold spans, read from the gold-mode words."""
    from src.models.phobert_seq import pair_inputs

    pairs, labels = [], []
    for rec in records:
        pairs.extend(pair_inputs(rec, rec["spans"]))
        labels.extend(label.split("#")[1] for *_, label in rec["spans"])
    return pairs, labels


def run_phobert(config: dict, args) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from src.models.phobert_seq import ID2LABEL, LABEL2ID, PolarityClassifier, encode_pair, fit
    from src.models.phobert_token import replace_dir

    overrides = {"epochs": args.epochs, "batch_size": args.batch_size, "gradient_accumulation_steps": args.accumulation}
    config = {**config, **{k: v for k, v in overrides.items() if v is not None}}
    debug = args.limit is not None or args.epochs is not None  # never overwrites a real seed's checkpoint or results
    suffix = "_debug" if debug else ""
    # --name keeps the seed and the debug suffix, so a loop over seeds never overwrites one checkpoint
    name = f"{args.name or 'e2_phobert_dev'}_{args.seed}{suffix}"
    out_dir = CHECKPOINTS / f"{args.name or 'phobert_seq'}_seed{args.seed}{suffix}"
    working = out_dir.with_name(f"{out_dir.name}.in_progress")  # out_dir only ever holds a finished run
    commit = git_commit()  # read now: HEAD can move during a long run
    if not debug:
        check_real_run(commit, config["batch_size"] * config["gradient_accumulation_steps"], args.allow_dirty)
    if args.allow_dirty:  # keep the actual source without making a commit on the user's behalf
        config["source_sha256"] = snapshot_source(ROOT)

    set_seed(args.seed)
    device = get_device()
    if args.require_cuda and device != "cuda":
        sys.exit("CUDA required for this run; CPU fallback is forbidden")
    fp16 = bool(config["fp16"]) and device == "cuda"
    settings = {"device": device, "max_length": config["max_length"], "batch_size": config["batch_size"], "fp16": fp16}
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        config["model_name"], num_labels=len(ID2LABEL), id2label=ID2LABEL, label2id=LABEL2ID,
    ).to(device)
    train_pairs, y_train = gold_pairs(load_jsonl(PROCESSED / "train.jsonl")[:args.limit])
    dev_pairs, y_dev = gold_pairs(load_jsonl(PROCESSED / "dev.jsonl"))
    print(f"device {device}, fp16 {fp16}, seed {args.seed}, {len(train_pairs)} train / {len(dev_pairs)} dev spans, "
          f"batch {config['batch_size']} x {config['gradient_accumulation_steps']}", flush=True)

    t0 = time.perf_counter()
    result = fit(PolarityClassifier(model, tokenizer, **settings), train_pairs, y_train, config, args.seed, working,
                 lambda classifier: polarity_scores(y_dev, classifier.predict(dev_pairs)))
    seconds = time.perf_counter() - t0
    peak_gib = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else None
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    # Score the saved checkpoint, not the last epoch in memory: this is also the proof that it loads.
    best = PolarityClassifier.load(working, **settings)
    s = score(best, dev_pairs, y_dev)
    del best  # safetensors can retain mapped files: release them before Windows directory renames
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    replace_dir(working, out_dir)  # with save_run below: a crash before here keeps the previous checkpoint and results
    checkpoint_sha256 = dir_sha256(out_dir)  # 06_evaluate checks that it evaluates this very checkpoint
    dev_truncated = sum(encode_pair(tokenizer, *pair, config["max_length"])[1] for pair in dev_pairs)
    path = save_run(
        name,
        {**config, "model": "phobert", "seed": args.seed, "limit": args.limit, "device": device, "gpu": gpu, "fp16_used": fp16,
         "selection": "dev macro-F1 per epoch, gold spans", "checkpoint": str(out_dir.relative_to(ROOT))},
        {**result, "checkpoint_sha256": checkpoint_sha256, "dev_truncated": dev_truncated, "dev_spans": len(dev_pairs),
         "seconds": round(seconds),
         "selected_on_grid_edge": grid_edges({"epoch": result["best_epoch"]}, {"epoch": list(range(1, config["epochs"] + 1))}),
         "peak_vram_gib": round(peak_gib, 2) if peak_gib is not None else None, "dev": s},
        commit,
    )
    print(f"best epoch {result['best_epoch']}: dev accuracy {s['accuracy']:.4f}, macro-F1 {s['macro_f1']:.4f}")
    print(f"truncated: train {result['train_truncated']}/{result['train_spans']}, dev {dev_truncated}/{len(dev_pairs)}")
    for pol, v in s["per_class"].items():
        print(f"  {pol:9} P {v['precision']:.4f} R {v['recall']:.4f} F1 {v['f1']:.4f} (n {v['support']})")
    print(f"{seconds:.0f}s, peak VRAM {peak_gib if peak_gib is None else round(peak_gib, 2)} GiB; "
          f"wrote {out_dir.relative_to(ROOT)} and {path.relative_to(ROOT)}")


def summarize_phobert(config: dict, allow_mixed_commits: bool = False) -> None:
    """E2: PhoBERT mean ± std (sample std, n-1) over the seeds, next to the majority baseline and LR."""
    runs = []
    for seed in config["seeds"]:
        path = RESULTS_DIR / f"e2_phobert_dev_{seed}.json"
        if not path.exists():
            sys.exit(f"{path.relative_to(ROOT)} is missing; train seed {seed} first")
        runs.append(json.loads(path.read_text(encoding="utf-8")))
    problems = seed_run_problems(runs, allow_mixed_commits)
    if problems:
        sys.exit("cannot summarize these seed runs:\n  " + "\n  ".join(problems))
    columns = {
        "accuracy": lambda s: s["accuracy"], "macro F1": lambda s: s["macro_f1"],
        "POSITIVE F1": lambda s: s["per_class"]["POSITIVE"]["f1"], "NEGATIVE F1": lambda s: s["per_class"]["NEGATIVE"]["f1"],
        "NEUTRAL F1": lambda s: s["per_class"]["NEUTRAL"]["f1"], "NEUTRAL R": lambda s: s["per_class"]["NEUTRAL"]["recall"],
    }

    def baseline(model: str) -> dict:
        return json.loads((RESULTS_DIR / f"e2_{model}_dev.json").read_text(encoding="utf-8"))["metrics"]["dev"]

    scores = [run["metrics"]["dev"] for run in runs]
    summary = {name: {"mean": statistics.mean(get(s) for s in scores), "std": statistics.stdev(get(s) for s in scores)}
               for name, get in columns.items()}
    rows = [{"model": label, **{name: percent(get(baseline(model))) for name, get in columns.items()}}
            for label, model in (("Majority", "majority"), ("TF-IDF + LR", "lr"))]
    rows.append({"model": f"PhoBERT ({len(runs)} seeds)",
                 **{name: f"{percent(v['mean'])} ± {percent(v['std'])}" for name, v in summary.items()}})
    write_table(rows, TABLES / "dev_e2_stage2", "E2: stage 2 (polarity) on gold dev spans")
    path = save_run(
        "e2_phobert_dev",
        {"model": "phobert", "seeds": config["seeds"], "commits": sorted({run["commit"] for run in runs})},
        {"summary": summary, "best_epochs": [run["metrics"]["best_epoch"] for run in runs]},
    )
    for row in rows:
        print(row)
    print(f"wrote {path.relative_to(ROOT)} and reports/tables/dev_e2_stage2.{{csv,tex}}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["majority", "lr", "phobert"], required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="use only the first N training comments (debug runs)")
    parser.add_argument("--name", default=None, help="PhoBERT: writes <name>_<seed> and checkpoints/<name>_seed<seed>, "
                                                     "plus _debug for a debug run")
    parser.add_argument("--epochs", type=int, default=None, help="PhoBERT: override the config; saved as a debug run")
    parser.add_argument("--batch-size", type=int, default=None, help="PhoBERT: override the config (8 on OOM)")
    parser.add_argument("--accumulation", type=int, default=None, help="PhoBERT: override the config (2 on OOM)")
    parser.add_argument("--summarize", action="store_true", help="PhoBERT: write the E2 mean ± std table from the seed runs")
    parser.add_argument("--allow-mixed-commits", action="store_true",
                        help="with --summarize: accept seeds from different or dirty commits (e.g. only docs changed between them)")
    parser.add_argument("--require-cuda", action="store_true", help="PhoBERT: fail instead of falling back to CPU")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="PhoBERT: train from uncommitted code, archiving and hashing the source (honest -dirty provenance)")
    args = parser.parse_args()
    training_flags = {"--limit": args.limit, "--name": args.name, "--epochs": args.epochs, "--batch-size": args.batch_size,
                      "--accumulation": args.accumulation, "--require-cuda": args.require_cuda or None,
                      "--allow-dirty": args.allow_dirty or None}
    phobert_only = [args.summarize, args.allow_mixed_commits, args.require_cuda, args.allow_dirty, args.name is not None,
                    *(v is not None for v in (args.epochs, args.batch_size, args.accumulation))]
    if args.model != "phobert" and any(phobert_only):
        parser.error("--summarize, --allow-mixed-commits, --require-cuda, --allow-dirty, --name, --epochs, --batch-size "
                     "and --accumulation need --model phobert")
    if args.allow_mixed_commits and not args.summarize:
        parser.error("--allow-mixed-commits only applies with --summarize")
    ignored = [flag for flag, value in training_flags.items() if value is not None]
    if args.summarize and ignored:
        parser.error(f"--summarize trains nothing, so {', '.join(ignored)} would have no effect")

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.model == "phobert":
        summarize_phobert(config, args.allow_mixed_commits) if args.summarize else run_phobert(config, args)
        return
    set_seed(args.seed)
    X_train, y_train = span_dataset(load_jsonl(PROCESSED / "train.jsonl")[:args.limit])
    X_dev, y_dev = span_dataset(load_jsonl(PROCESSED / "dev.jsonl"))
    print(f"train spans {len(X_train)}, dev spans {len(X_dev)}")

    if args.model == "majority":
        grid_params = [{}]
        make = lambda **_: linear.make_majority().named_steps["clf"]  # noqa: E731
    else:
        grid_params = [{"C": C, "class_weight": cw} for C, cw in product(config["C"], config["class_weight"])]
        make = lambda **p: linear.make_lr_classifier(**p, seed=args.seed)  # noqa: E731

    features = make_features()
    F_train = features.fit_transform(X_train)  # as Pipeline.fit does, so results match the per-config pipeline
    F_dev = features.transform(X_dev)
    grid, best = [], None
    for params in grid_params:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)  # recorded per row as "converged" instead
            clf = make(**params).fit(F_train, y_train)
        s = score(clf, F_dev, y_dev)
        grid.append(summary(params, s, clf))
        print(f"{params or 'majority'}: acc {s['accuracy']:.4f} macro-F1 {s['macro_f1']:.4f} "
              f"NEUTRAL recall {s['per_class']['NEUTRAL']['recall']:.4f}"
              + ("" if grid[-1].get("converged", True) else " (NOT CONVERGED)"))
        if best is None or s["macro_f1"] > best[2]["macro_f1"]:
            best = (params, clf, s)

    params, clf, s = best
    model = Pipeline([("features", features), ("clf", clf)])
    debug = "" if args.limit is None else "_debug"
    out_path = CHECKPOINTS / f"{args.model}{debug}.joblib"
    linear.save(model, out_path)
    path = save_run(
        f"e2_{args.model}_dev{debug}",
        {**config, "model": args.model, "seed": args.seed, "limit": args.limit, "selected": params,
         "selected_on_grid_edge": grid_edges(params, config),
         "selection": "dev macro-F1 on gold spans", "checkpoint": str(out_path.relative_to(ROOT))},
        {"grid": grid, "dev": s},
    )
    print(f"selected {params or 'majority'}: dev acc {s['accuracy']:.4f}, macro-F1 {s['macro_f1']:.4f}")
    for pol, v in s["per_class"].items():
        print(f"  {pol:9} P {v['precision']:.4f} R {v['recall']:.4f} F1 {v['f1']:.4f} (n {v['support']})")
    print(f"wrote {out_path.relative_to(ROOT)} and {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
