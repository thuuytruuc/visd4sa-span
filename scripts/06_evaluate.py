"""Exact/partial span F1, triple F1 (oracle vs pipeline), confusion matrices, LaTeX/CSV tables. Spec §7.

Runs the system end to end on a split through `src.pipeline.predict` (the same code as the demo):

- E1  stage 1 on inference-mode tokens: exact/partial micro and macro F1, per-aspect F1,
      aspect x aspect confusion;
- E2  stage 2 on gold spans: majority baseline vs the system, accuracy, macro-F1, 3x3 confusion;
- E6  class_weight None vs balanced, read from the stage-2 grid (reports/results/e2_lr_dev.json);
- E7  triple F1 with stage 2 on gold spans (oracle) vs on predicted spans (pipeline).

Writes reports/results/eval_{system}_{split}.json, reports/tables/{split}_{system}_*.{csv,tex},
reports/figures/{split}_{system}_confusion_*.pdf and the predictions (offsets only) to
checkpoints/predictions/{system}_{split}.jsonl. Test is run once, after configs are frozen
(spec §6), so `--split test` needs `--confirm-test`.

SYS-DL runs once per `--seed`, pairing stage-1 seed i with stage-2 seed i, on the segmentation precomputed in
data/processed (no Java needed). Each seed writes its JSON, predictions and confusion figures; `--summarize`
then writes reports/tables/{split}_dl_e7_triple.{csv,tex} with the mean ± std over the seeds.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.validate import ASPECTS, load_jsonl, write_jsonl  # noqa: E402
from src.eval.confusion import aspect_confusion, polarity_confusion  # noqa: E402
from src.eval.span_metrics import polarity_scores, stage1_scores, triple_scores  # noqa: E402
from src.eval.tables import PAPER, percent, plot_confusion, write_table  # noqa: E402
from src.pipeline.predict import predict_polarity, predict_spans, read_dl  # noqa: E402
from src.utils import RESULTS_DIR, ROOT, save_run, seed_run_problems  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"
CHECKPOINTS = ROOT / "checkpoints"
SEQ_CONFIG = ROOT / "configs" / "phobert_seq.yaml"  # the seeds of SYS-DL


def span_row(name: str, s: dict) -> dict:
    m = s["micro"]
    return {"setting": name, "micro P": m["precision"], "micro R": m["recall"], "micro F1": m["f1"],
            "macro F1": s["macro_f1"]}


def paper_row(name: str, p: dict) -> dict:
    return {"setting": name, "micro P": p["micro_p"], "micro R": p["micro_r"], "micro F1": p["micro_f1"],
            "macro F1": p["macro_f1"]}


def polarity_row(name: str, s: dict) -> dict:
    return {"model": name, "accuracy": s["accuracy"], "macro F1": s["macro_f1"],
            **{f"{pol} F1": v["f1"] for pol, v in s["per_class"].items()},
            "NEUTRAL R": s["per_class"]["NEUTRAL"]["recall"]}


def summarize_dl(split: str, allow_mixed_commits: bool = False) -> None:
    """E7 for SYS-DL: oracle and pipeline triple scores, mean ± std (sample std, n-1) over the seeds."""
    seeds = yaml.safe_load(SEQ_CONFIG.read_text(encoding="utf-8"))["seeds"]
    runs = []
    for seed in seeds:
        path = RESULTS_DIR / f"eval_dl_{split}_{seed}.json"
        if not path.exists():
            sys.exit(f"{path.relative_to(ROOT)} is missing; evaluate seed {seed} first")
        runs.append(json.loads(path.read_text(encoding="utf-8")))
    problems = seed_run_problems(runs, allow_mixed_commits, require_gpu=False)
    if problems:
        sys.exit("cannot summarize these seed runs:\n  " + "\n  ".join(problems))

    def cells(label: str, key: str, mode: str) -> dict:
        per_seed = [span_row(label, run["metrics"][key][mode]) for run in runs]
        return {"setting": label, **{
            column: f"{percent(statistics.mean(r[column] for r in per_seed))} ± {percent(statistics.stdev(r[column] for r in per_seed))}"
            for column in per_seed[0] if column != "setting"
        }}

    rows = [cells("Oracle, exact", "triple_oracle", "exact"), cells("Oracle, partial", "triple_oracle", "partial"),
            cells("Pipeline, exact", "triple_pipeline", "exact"), cells("Pipeline, partial", "triple_pipeline", "partial")]
    paper = paper_row("Paper, exact (test)", PAPER["aspect_polarity"])
    rows.append({k: percent(v) if isinstance(v, float) else v for k, v in paper.items()})
    write_table(rows, TABLES / f"{split}_dl_e7_triple", f"End-to-end triple F1, oracle vs pipeline, {split}, SYS-DL ({len(runs)} seeds)")
    path = save_run(f"eval_dl_{split}", {"system": "dl", "split": split, "seeds": seeds,
                                         "commits": sorted({run["commit"] for run in runs})}, {"table": rows})
    for row in rows:
        print(row)
    print(f"wrote {path.relative_to(ROOT)} and reports/tables/{split}_dl_e7_triple.{{csv,tex}}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=["ml", "dl"], required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--confirm-test", action="store_true", help="required for --split test (run once, spec §6)")
    parser.add_argument("--seed", type=int, default=None, help="SYS-DL: pair stage-1 and stage-2 models of this seed")
    parser.add_argument("--summarize", action="store_true", help="SYS-DL: write the E7 mean ± std table from the seed runs")
    parser.add_argument("--allow-mixed-commits", action="store_true", help="with --summarize: accept seeds from different or dirty commits")
    args = parser.parse_args()
    if args.split == "test" and not args.confirm_test:
        parser.error("test is evaluated once with frozen configs (spec §6); pass --confirm-test")
    if args.system == "ml" and (args.seed is not None or args.summarize or args.allow_mixed_commits):
        parser.error("--seed, --summarize and --allow-mixed-commits need --system dl")
    if args.allow_mixed_commits and not args.summarize:
        parser.error("--allow-mixed-commits only applies with --summarize")
    if args.summarize and args.seed is not None:
        parser.error("--summarize reads every seed's results, so --seed would have no effect")
    if args.system == "dl" and not args.summarize and args.seed is None:
        parser.error("--system dl evaluates one seed: pass --seed, or --summarize")
    if args.summarize:
        summarize_dl(args.split, args.allow_mixed_commits)
        return

    is_dl = args.system == "dl"
    tag = f"{args.split}_dl_seed{args.seed}" if is_dl else f"{args.split}_{args.system}"
    records = load_jsonl(PROCESSED / f"{args.split}.jsonl")
    texts = [r["text"] for r in records]
    gold = [[tuple(s) for s in r["spans"]] for r in records]

    t0 = time.perf_counter()
    if is_dl:
        models = read_dl(args.seed)
        infer = [r["infer"] for r in records]  # no gold information; gold spans below read the gold-mode words
        stage1 = predict_spans(texts, "dl", models, infer)
        pipeline = predict_polarity(texts, stage1, "dl", models, infer)
        oracle = predict_polarity(texts, gold, "dl", models, records)
    else:
        stage1 = predict_spans(texts, args.system)
        pipeline = predict_polarity(texts, stage1, args.system)
        oracle = predict_polarity(texts, gold, args.system)
    seconds = time.perf_counter() - t0
    print(f"predicted {len(texts)} comments in {seconds:.1f}s")
    prediction_name = f"dl_{args.split}_{args.seed}" if is_dl else f"{args.system}_{args.split}"
    write_jsonl(CHECKPOINTS / "predictions" / f"{prediction_name}.jsonl", [
        {"id": r["id"], "stage1": [list(s) for s in s1], "pipeline": p, "oracle": o}
        for r, s1, p, o in zip(records, stage1, pipeline, oracle)
    ])

    # E1
    s1 = stage1_scores(gold, stage1)
    asp_labels, asp_matrix = aspect_confusion(gold, stage1)
    # E2 (gold spans)
    gold_pol = [label.split("#")[1] for doc in gold for *_, label in doc]
    oracle_pol = [label.split("#")[1] for doc in oracle for *_, label in doc]
    s2 = polarity_scores(gold_pol, oracle_pol)
    pol_labels, pol_matrix = polarity_confusion(gold_pol, oracle_pol)
    s2_rows = []
    majority_path = CHECKPOINTS / "majority.joblib"
    if args.system == "ml" and majority_path.exists():
        from src.features.tfidf import span_inputs
        from src.models import linear

        majority = linear.load(majority_path)
        flat = [x for text, doc in zip(texts, gold) for x in span_inputs(text, doc)]
        s2_rows.append(polarity_row("Majority", polarity_scores(gold_pol, list(majority.predict(flat)))))
    s2_rows.append(polarity_row({"ml": "TF-IDF + LR", "dl": "PhoBERT"}[args.system], s2))
    # E7
    t_oracle, t_pipeline = triple_scores(gold, oracle), triple_scores(gold, pipeline)

    if not is_dl:  # SYS-DL's tables hold the mean ± std over the seeds: see --summarize
        write_table(
            [span_row("Exact", s1["exact"]), span_row("Partial", s1["partial"]),
             paper_row("Paper, exact (test)", PAPER["aspect"])],
            TABLES / f"{tag}_stage1", f"Stage 1 (span + aspect), {args.split}, SYS-{args.system.upper()}",
        )
        write_table(
            [{"aspect": a, "gold": s1["exact"]["per_label"][a]["gold"],
              "exact F1": s1["exact"]["per_label"][a]["f1"], "partial F1": s1["partial"]["per_label"][a]["f1"]}
             for a in ASPECTS],
            TABLES / f"{tag}_stage1_aspects", f"Stage 1 F1 per aspect, {args.split}, SYS-{args.system.upper()}",
        )
        write_table(s2_rows, TABLES / f"{tag}_stage2", f"Stage 2 (polarity) on gold spans, {args.split}")
        write_table(
            [span_row("Oracle, exact", t_oracle["exact"]), span_row("Oracle, partial", t_oracle["partial"]),
             span_row("Pipeline, exact", t_pipeline["exact"]), span_row("Pipeline, partial", t_pipeline["partial"]),
             paper_row("Paper, exact (test)", PAPER["aspect_polarity"])],
            TABLES / f"{tag}_e7_triple", f"End-to-end triple F1, oracle vs pipeline, {args.split}, SYS-{args.system.upper()}",
        )
    grid_path = RESULTS_DIR / "e2_lr_dev.json"
    if args.system == "ml" and args.split == "dev" and grid_path.exists():
        run = json.loads(grid_path.read_text(encoding="utf-8"))
        from src.models import linear

        clf = linear.load(CHECKPOINTS / "lr.joblib").named_steps["clf"].get_params()
        if any(clf[k] != v for k, v in run["config"]["selected"].items()):
            sys.exit(f"{grid_path.relative_to(ROOT)} selected {run['config']['selected']}, but checkpoints/lr.joblib "
                     f"has C={clf['C']}, class_weight={clf['class_weight']}; retrain stage 2 so E6 matches the model")
        grid = run["metrics"]["grid"]
        write_table(
            [{"C": g["C"], "class weight": g["class_weight"] or "none", "accuracy": g["accuracy"],
              "macro F1": g["macro_f1"], "NEUTRAL R": g["neutral_recall"], "NEUTRAL F1": g["neutral_f1"]}
             for g in grid],
            TABLES / "dev_ml_e6_class_weight", "E6: LR class weight vs NEUTRAL recall (dev, gold spans)",
        )
    plot_confusion(asp_labels, asp_matrix, FIGURES / f"{tag}_confusion_aspect.pdf", "Aspect (rows gold)")
    plot_confusion(pol_labels, pol_matrix, FIGURES / f"{tag}_confusion_polarity.pdf", "Polarity on gold spans")

    metrics = {"stage1": s1, "stage1_confusion": {"labels": asp_labels, "matrix": asp_matrix},
               "stage2_oracle": {**s2, "confusion": {"labels": pol_labels, "matrix": pol_matrix}},
               "stage2_table": s2_rows, "triple_oracle": t_oracle, "triple_pipeline": t_pipeline}
    if is_dl:  # the seconds go with the metrics, so seed runs can be compared by their config
        run_name = f"eval_dl_{args.split}_{args.seed}"
        run_config = {"system": "dl", "split": args.split, "seed": args.seed,
                      "checkpoint": {"stage1": f"checkpoints/phobert_token_seed{args.seed}",
                                     "stage2": f"checkpoints/phobert_seq_seed{args.seed}"}}
        metrics["seconds"] = round(seconds, 1)
    else:
        run_name = f"eval_{args.system}_{args.split}"
        run_config = {"system": args.system, "split": args.split, "seconds": round(seconds, 1)}
    path = save_run(run_name, run_config, metrics)

    e1_path = RESULTS_DIR / f"e1_phobert_dev_{args.seed}.json"
    if is_dl and args.split == "dev" and e1_path.exists():
        trained = json.loads(e1_path.read_text(encoding="utf-8"))["metrics"]["dev"]["infer"]["exact"]["micro"]["f1"]
        now = s1["exact"]["micro"]["f1"]
        print(f"stage 1 exact micro F1 {now:.4f}; at training {trained:.4f}"
              + ("" if abs(now - trained) < 1e-4 else " (WARNING: differs: is this the checkpoint E1 trained?)"))

    print(f"E1 stage 1   exact micro F1 {s1['exact']['micro']['f1']:.4f} macro {s1['exact']['macro_f1']:.4f} | "
          f"partial micro {s1['partial']['micro']['f1']:.4f} macro {s1['partial']['macro_f1']:.4f}")
    for row in s2_rows:
        print(f"E2 {row['model']:12} acc {row['accuracy']:.4f} macro-F1 {row['macro F1']:.4f} "
              f"NEUTRAL R {row['NEUTRAL R']:.4f}")
    for name, t in (("oracle", t_oracle), ("pipeline", t_pipeline)):
        print(f"E7 {name:9} triple exact micro {t['exact']['micro']['f1']:.4f} macro {t['exact']['macro_f1']:.4f} | "
              f"partial micro {t['partial']['micro']['f1']:.4f} macro {t['partial']['macro_f1']:.4f}")
    print(f"wrote {path.relative_to(ROOT)}, reports/tables/{tag}_*, reports/figures/{tag}_*")


if __name__ == "__main__":
    main()
