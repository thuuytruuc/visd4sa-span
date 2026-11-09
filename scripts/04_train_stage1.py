"""Train stage 1 (span + aspect): CRF (SYS-ML) or PhoBERT token classification (SYS-DL). Spec §5.5.

CRF: trains on the gold-cut train tokens (data/processed/train.jsonl), runs the c1 x c2 grid of
the config in parallel, and scores every config on dev in **inference mode** (tokens without
gold cuts, decoded to character spans). The config with the best dev exact micro-F1 is copied
to checkpoints/crf.crfsuite; reports/results/e1_crf_dev.json holds the grid and the full
scores of the best config (also on gold-cut dev tokens, for token accuracy and seqeval).
"""
import argparse
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.to_bio import bio_to_spans  # noqa: E402
from src.data.tokenize import Token  # noqa: E402
from src.data.validate import load_jsonl  # noqa: E402
from src.eval.span_metrics import seqeval_scores, stage1_scores, token_accuracy  # noqa: E402
from src.utils import ROOT, atomic_write, grid_edges, save_run  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
CHECKPOINTS = ROOT / "checkpoints"


def decode(records: list[dict], tags: list[list[str]], mode: str) -> list[list[tuple]]:
    out = []
    for rec, t in zip(records, tags):
        tokens = [Token(*tok) for tok in (rec if mode == "gold" else rec["infer"])["tokens"]]
        out.append(bio_to_spans(tokens, t))
    return out


def evaluate_crf(tagger, dev: list[dict], full: bool = False) -> dict:
    from src.models.crf import featurize

    gold = [rec["spans"] for rec in dev]
    infer_tags = tagger.predict(featurize(dev, "infer"))
    scores = {"infer": stage1_scores(gold, decode(dev, infer_tags, "infer"))}
    if full:
        gold_tags = [rec["tags"] for rec in dev]
        pred_tags = tagger.predict(featurize(dev, "gold"))
        scores["gold_cut"] = stage1_scores(gold, decode(dev, pred_tags, "gold"))
        scores["gold_cut"]["token_accuracy"] = token_accuracy(gold_tags, pred_tags)
        scores["gold_cut"]["seqeval"] = seqeval_scores(gold_tags, pred_tags)
    return scores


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["crf", "phobert"], required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="use only the first N training comments (debug runs)")
    parser.add_argument("--jobs", type=int, default=5, help="CRF grid configs trained in parallel")
    parser.add_argument("--name", default=None, help="results file name (default e1_<model>_dev)")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    if args.model == "crf":
        run_crf(config, args)
    else:
        raise NotImplementedError("PhoBERT token classification is Phase 6")


if __name__ == "__main__":
    main()
