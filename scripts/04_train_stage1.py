"""Train stage 1 (span + aspect): CRF (SYS-ML) or PhoBERT token classification (SYS-DL). Spec §5.5.

CRF: trains on the gold-cut train tokens (data/processed/train.jsonl), runs the c1 x c2 grid of
the config in parallel, and scores every config on dev in **inference mode** (tokens without
gold cuts, decoded to character spans). The config with the best dev exact micro-F1 is copied
to checkpoints/crf.crfsuite; reports/results/e1_crf_dev.json holds the grid and the full
scores of the best config (also on gold-cut dev tokens, for token accuracy and seqeval).

PhoBERT: one run per `--seed`, on segmented gold-cut training words. Each epoch is scored on dev in
inference mode and the best one is kept in checkpoints/phobert_token_seed<seed>/; results go to
reports/results/e1_phobert_dev_<seed>.json. `--summarize` then writes the E1 mean ± std tables.
"""
import argparse
import gc
import hashlib
import json
import shutil
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.to_bio import bio_to_spans  # noqa: E402
from src.data.tokenize import Token  # noqa: E402
from src.data.validate import ASPECTS, load_jsonl  # noqa: E402
from src.eval.span_metrics import seqeval_scores, stage1_scores, token_accuracy  # noqa: E402
from src.eval.tables import PAPER, percent, write_table  # noqa: E402
from src.utils import RESULTS_DIR, ROOT, atomic_write, git_commit, grid_edges, save_run, seed_run_problems  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
CHECKPOINTS = ROOT / "checkpoints"
TABLES = ROOT / "reports" / "tables"
EFFECTIVE_BATCH = 16  # spec §5.5: batch 16, or 8 x 2 accumulation on OOM


def decode(records: list[dict], tags: list[list[str]], mode: str) -> list[list[tuple]]:
    out = []
    for rec, t in zip(records, tags):
        tokens = [Token(*tok) for tok in (rec if mode == "gold" else rec["infer"])["tokens"]]
        out.append(bio_to_spans(tokens, t))
    return out


def evaluate(predict_tags, dev: list[dict], full: bool = False) -> dict:
    """Scores for `predict_tags(records, mode)`: inference-mode tokens and, with `full`, gold-cut tokens."""
    gold = [rec["spans"] for rec in dev]
    scores = {"infer": stage1_scores(gold, decode(dev, predict_tags(dev, "infer"), "infer"))}
    if full:
        gold_tags = [rec["tags"] for rec in dev]
        pred_tags = predict_tags(dev, "gold")
        scores["gold_cut"] = stage1_scores(gold, decode(dev, pred_tags, "gold"))
        scores["gold_cut"]["token_accuracy"] = token_accuracy(gold_tags, pred_tags)
        scores["gold_cut"]["seqeval"] = seqeval_scores(gold_tags, pred_tags)
    return scores


def evaluate_crf(tagger, dev: list[dict], full: bool = False) -> dict:
    from src.models.crf import featurize

    return evaluate(lambda records, mode: tagger.predict(featurize(records, mode)), dev, full)


def train_one(c1: float, c2: float, max_iter: int, limit: int | None, model_path: str) -> dict:
    from src.models.crf import CRFTagger, featurize

    t0 = time.perf_counter()
    train = load_jsonl(PROCESSED / "train.jsonl")[:limit]
    dev = load_jsonl(PROCESSED / "dev.jsonl")
    tagger = CRFTagger(c1, c2, max_iter, model_path).fit(featurize(train, "gold"), [r["tags"] for r in train])
    scores = evaluate_crf(tagger, dev)["infer"]
    return {
        "c1": c1, "c2": c2, "model_path": str(Path(model_path).relative_to(ROOT)), "seconds": round(time.perf_counter() - t0),
        "exact_micro_f1": scores["exact"]["micro"]["f1"], "exact_macro_f1": scores["exact"]["macro_f1"],
        "partial_micro_f1": scores["partial"]["micro"]["f1"], "partial_macro_f1": scores["partial"]["macro_f1"],
    }


def run_crf(config: dict, args) -> None:
    grid_dir = CHECKPOINTS / "crf_grid"
    jobs = [
        (c1, c2, config["max_iter"], args.limit, str(grid_dir / f"crf_c1-{c1}_c2-{c2}.crfsuite"))
        for c1, c2 in product(config["c1"], config["c2"])
    ]
    grid = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for row in pool.map(train_one, *zip(*jobs)):
            grid.append(row)
            print(f"c1={row['c1']:<5} c2={row['c2']:<5} exact {row['exact_micro_f1']:.4f} "
                  f"macro {row['exact_macro_f1']:.4f} partial {row['partial_micro_f1']:.4f} ({row['seconds']}s)")
    best = max(grid, key=lambda r: r["exact_micro_f1"])
    out_path = CHECKPOINTS / ("crf.crfsuite" if args.limit is None else "crf_debug.crfsuite")
    with open(ROOT / best["model_path"], "rb") as src, atomic_write(out_path, binary=True) as dst:
        shutil.copyfileobj(src, dst)  # atomic: the running demo never loads a half-copied model

    from src.models.crf import CRFTagger

    scores = evaluate_crf(CRFTagger.load(out_path), load_jsonl(PROCESSED / "dev.jsonl"), full=True)
    name = args.name or ("e1_crf_dev" if args.limit is None else "e1_crf_dev_debug")
    path = save_run(
        name,
        {**config, "model": "crf", "limit": args.limit, "selected": {"c1": best["c1"], "c2": best["c2"]},
         "selected_on_grid_edge": grid_edges({"c1": best["c1"], "c2": best["c2"]}, config),
         "selection": "dev exact micro-F1, inference-mode tokens", "checkpoint": str(out_path.relative_to(ROOT))},
        {"grid": grid, "dev": scores},
    )
    ex = scores["infer"]["exact"]
    print(f"best c1={best['c1']} c2={best['c2']}: dev exact micro P/R/F1 "
          f"{ex['micro']['precision']:.4f}/{ex['micro']['recall']:.4f}/{ex['micro']['f1']:.4f}, "
          f"macro F1 {ex['macro_f1']:.4f}; partial micro F1 {scores['infer']['partial']['micro']['f1']:.4f}")
    for aspect, s in ex["per_label"].items():
        print(f"  {aspect:12} F1 {s['f1']:.4f} (gold {s['gold']})")
    print(f"wrote {out_path.relative_to(ROOT)} and {path.relative_to(ROOT)}")


def run_phobert(config: dict, args) -> None:
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    from src.models.phobert_token import ID2LABEL, LABEL2ID, PhoBERTTagger, encode_cached, fit, replace_dir
    from src.utils import get_device, set_seed

    overrides = {"epochs": args.epochs, "batch_size": args.batch_size, "gradient_accumulation_steps": args.accumulation}
    config = {**config, **{k: v for k, v in overrides.items() if v is not None}}
    debug = args.limit is not None or args.epochs is not None  # never overwrites a real seed's checkpoint or results
    suffix = "_debug" if debug else ""
    name = args.name or f"e1_phobert_dev_{args.seed}{suffix}"
    out_dir = CHECKPOINTS / (args.name or f"phobert_token_seed{args.seed}{suffix}")
    working = out_dir.with_name(f"{out_dir.name}.in_progress")  # out_dir only ever holds a finished run
    commit = git_commit()  # read now: HEAD can move during a long run
    effective_batch = config["batch_size"] * config["gradient_accumulation_steps"]
    if not debug and commit.endswith("-dirty") and not getattr(args, "allow_dirty", False):
        sys.exit("uncommitted code or config changes: commit them first, or results can't be traced to the code (--limit or --epochs for a debug run)")
    if not debug and effective_batch != EFFECTIVE_BATCH:
        sys.exit(f"effective batch is {effective_batch}, but spec §5.5 needs {EFFECTIVE_BATCH}: use batch 16, or --batch-size 8 --accumulation 2")

    if getattr(args, "allow_dirty", False):
        # Keep the actual source without making a commit on the user's behalf.
        files = sorted([*ROOT.glob("src/**/*.py"), *ROOT.glob("scripts/*.py"), *ROOT.glob("tests/**/*.py"),
                        *ROOT.glob("configs/**/*.yaml"), ROOT / "requirements.txt"])
        manifest = {str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in files}
        digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        snapshot = ROOT / "logs" / "source_snapshots" / digest
        for p in files:
            target = snapshot / p.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(p, target)
            if hashlib.sha256(target.read_bytes()).hexdigest() != manifest[str(p.relative_to(ROOT)).replace("\\", "/")]:
                raise RuntimeError(f"source snapshot differs: {target}")
        (snapshot / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        config["source_sha256"] = digest

    set_seed(args.seed)
    device = get_device()
    if getattr(args, "require_cuda", False) and device != "cuda":
        raise RuntimeError("CUDA required for this experiment; CPU fallback is forbidden")
    fp16 = bool(config["fp16"]) and device == "cuda"  # spec §5.5: fp16 on the GPU; the laptop CPU stays fp32
    tagger_args = {"device": device, "max_length": config["max_length"], "batch_size": config["batch_size"], "fp16": fp16}
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    model = AutoModelForTokenClassification.from_pretrained(
        config["model_name"], num_labels=len(ID2LABEL), id2label=ID2LABEL, label2id=LABEL2ID,
    ).to(device)
    train = load_jsonl(PROCESSED / "train.jsonl")[:args.limit]
    dev = load_jsonl(PROCESSED / "dev.jsonl")
    print(f"device {device}, fp16 {fp16}, seed {args.seed}, {len(train)} train / {len(dev)} dev comments, "
          f"batch {config['batch_size']} x {config['gradient_accumulation_steps']}", flush=True)

    t0 = time.perf_counter()
    result = fit(PhoBERTTagger(model, tokenizer, **tagger_args), train, config, args.seed, working,
                 lambda tagger: evaluate(tagger.predict_records, dev)["infer"])
    seconds = time.perf_counter() - t0
    peak_gib = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else None
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    # Score the saved checkpoint, not the last epoch in memory: this is also the proof that it loads.
    best = PhoBERTTagger.load(working, **tagger_args)
    scores = evaluate(best.predict_records, dev, full=True)
    # safetensors can retain mapped files: release them before Windows directory renames.
    del best
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    replace_dir(working, out_dir)  # with save_run below: a crash before here keeps the previous checkpoint and results
    dev_truncated = sum(encode_cached(tokenizer, tuple(r["infer"]["word_text"]), config["max_length"]).truncated for r in dev)
    path = save_run(
        name,
        {**config, "model": "phobert", "seed": args.seed, "limit": args.limit, "device": device, "gpu": gpu,
         "fp16_used": fp16, "selection": "dev exact micro-F1 per epoch, inference-mode tokens",
         "checkpoint": str(out_dir.relative_to(ROOT))},
        {**result, "dev_truncated": dev_truncated, "dev_comments": len(dev), "seconds": round(seconds),
         "selected_on_grid_edge": grid_edges({"epoch": result["best_epoch"]}, {"epoch": list(range(1, config["epochs"] + 1))}),
         "peak_vram_gib": round(peak_gib, 2) if peak_gib is not None else None, "dev": scores},
        commit,
    )
    ex = scores["infer"]["exact"]
    print(f"best epoch {result['best_epoch']}: dev exact micro P/R/F1 "
          f"{ex['micro']['precision']:.4f}/{ex['micro']['recall']:.4f}/{ex['micro']['f1']:.4f}, "
          f"macro F1 {ex['macro_f1']:.4f}; partial micro F1 {scores['infer']['partial']['micro']['f1']:.4f}")
    print(f"truncated (Q-7): train {result['train_truncated']}/{result['train_comments']}, dev {dev_truncated}/{len(dev)}")
    for aspect, s in ex["per_label"].items():
        print(f"  {aspect:12} F1 {s['f1']:.4f} (gold {s['gold']})")
    print(f"{seconds:.0f}s, peak VRAM {peak_gib if peak_gib is None else round(peak_gib, 2)} GiB; "
          f"wrote {out_dir.relative_to(ROOT)} and {path.relative_to(ROOT)}")


def summarize_phobert(config: dict, allow_mixed_commits: bool = False) -> None:
    """Mean ± std (sample std, n-1) over the seeds of the config, next to the CRF and the paper (E1).
    Refuses seed runs that are not comparable (spec §6), so the table can't silently mix settings."""
    runs = []
    for seed in config["seeds"]:
        path = RESULTS_DIR / f"e1_phobert_dev_{seed}.json"
        if not path.exists():
            sys.exit(f"{path.relative_to(ROOT)} is missing; train seed {seed} first")
        runs.append(json.loads(path.read_text(encoding="utf-8")))
    problems = seed_run_problems(runs, allow_mixed_commits)
    if problems:
        sys.exit("cannot summarize these seed runs:\n  " + "\n  ".join(problems))
    commits = {run["commit"] for run in runs}

    crf = json.loads((RESULTS_DIR / "e1_crf_dev.json").read_text(encoding="utf-8"))["metrics"]["dev"]["infer"]
    phobert = [run["metrics"]["dev"]["infer"] for run in runs]
    columns = {
        "exact micro P": lambda s: s["exact"]["micro"]["precision"],
        "exact micro R": lambda s: s["exact"]["micro"]["recall"],
        "exact micro F1": lambda s: s["exact"]["micro"]["f1"],
        "exact macro F1": lambda s: s["exact"]["macro_f1"],
        "partial micro F1": lambda s: s["partial"]["micro"]["f1"],
        "partial macro F1": lambda s: s["partial"]["macro_f1"],
    }

    def mean_std(values: list[float]) -> dict:
        return {"mean": statistics.mean(values), "std": statistics.stdev(values)}

    def cell(stats: dict) -> str:
        return f"{percent(stats['mean'])} ± {percent(stats['std'])}"

    summary = {name: mean_std([get(s) for s in phobert]) for name, get in columns.items()}
    per_aspect = {a: mean_std([s["exact"]["per_label"][a]["f1"] for s in phobert]) for a in ASPECTS}
    paper = PAPER["aspect"]
    write_table(
        [{"model": "CRF", **{name: percent(get(crf)) for name, get in columns.items()}},
         {"model": f"PhoBERT ({len(runs)} seeds)", **{name: cell(s) for name, s in summary.items()}},
         {"model": "Paper (test)", "exact micro P": percent(paper["micro_p"]), "exact micro R": percent(paper["micro_r"]),
          "exact micro F1": percent(paper["micro_f1"]), "exact macro F1": percent(paper["macro_f1"]),
          "partial micro F1": None, "partial macro F1": None}],
        TABLES / "dev_e1_stage1", "E1: stage 1 (span + aspect) on dev, inference mode; the paper's row is on test",
    )
    write_table(
        [{"aspect": a, "gold": crf["exact"]["per_label"][a]["gold"], "CRF": percent(crf["exact"]["per_label"][a]["f1"]),
          "PhoBERT": cell(per_aspect[a])} for a in ASPECTS],
        TABLES / "dev_e1_aspects", "E1: exact F1 per aspect on dev, inference mode",
    )
    path = save_run(
        "e1_phobert_dev",
        {"model": "phobert", "seeds": config["seeds"], "commits": sorted(commits)},
        {"summary": summary, "per_aspect_exact_f1": per_aspect, "best_epochs": [r["metrics"]["best_epoch"] for r in runs]},
    )
    for name, s in summary.items():
        print(f"{name:18} CRF {percent(columns[name](crf))} | PhoBERT {cell(s)}")
    print(f"wrote {path.relative_to(ROOT)} and reports/tables/dev_e1_{{stage1,aspects}}.{{csv,tex}}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["crf", "phobert"], required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="use only the first N training comments (debug runs)")
    parser.add_argument("--jobs", type=int, default=5, help="CRF grid configs trained in parallel")
    parser.add_argument("--name", default=None, help="results file name (default e1_<model>_dev)")
    parser.add_argument("--epochs", type=int, default=None, help="PhoBERT: override the config; saved as a debug run")
    parser.add_argument("--batch-size", type=int, default=None, help="PhoBERT: override the config (8 on OOM)")
    parser.add_argument("--accumulation", type=int, default=None, help="PhoBERT: override the config (2 on OOM)")
    parser.add_argument("--summarize", action="store_true", help="PhoBERT: write the E1 mean ± std table from the seed runs")
    parser.add_argument("--allow-mixed-commits", action="store_true",
                        help="with --summarize: accept seeds from different or dirty commits (e.g. only docs changed between them)")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="PhoBERT: archive and hash current source, retaining honest -dirty provenance without a commit")
    parser.add_argument("--require-cuda", action="store_true", help="PhoBERT: fail instead of falling back to CPU")
    args = parser.parse_args()
    phobert_only = [args.summarize, args.allow_mixed_commits, args.allow_dirty, args.require_cuda,
                    *(v is not None for v in (args.epochs, args.batch_size, args.accumulation))]
    if args.model == "crf" and any(phobert_only):
        parser.error("--summarize, --allow-mixed-commits, --epochs, --batch-size and --accumulation need --model phobert")
    if args.allow_mixed_commits and not args.summarize:
        parser.error("--allow-mixed-commits only applies with --summarize")
    training_flags = {"--limit": args.limit, "--name": args.name, "--epochs": args.epochs, "--batch-size": args.batch_size,
                      "--accumulation": args.accumulation}
    ignored = [flag for flag, value in training_flags.items() if value is not None]
    if args.summarize and ignored:
        parser.error(f"--summarize trains nothing, so {', '.join(ignored)} would have no effect")
    if args.summarize and (args.allow_dirty or args.require_cuda):
        parser.error("--allow-dirty and --require-cuda only apply to training")
    config = yaml.safe_load(Path(args.config).read_text())
    if args.model == "crf":
        run_crf(config, args)
    elif args.summarize:
        summarize_phobert(config, args.allow_mixed_commits)
    else:
        run_phobert(config, args)


if __name__ == "__main__":
    main()
