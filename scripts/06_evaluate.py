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
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.validate import ASPECTS, load_jsonl, write_jsonl  # noqa: E402
from src.eval.confusion import aspect_confusion, polarity_confusion  # noqa: E402
from src.eval.span_metrics import polarity_scores, stage1_scores, triple_scores  # noqa: E402
from src.eval.tables import plot_confusion, write_table  # noqa: E402
from src.pipeline.predict import predict_polarity, predict_spans  # noqa: E402
from src.utils import RESULTS_DIR, ROOT, save_run  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"
CHECKPOINTS = ROOT / "checkpoints"

# Thanh et al. (2021), best model, test set (spec §4.3). For reference next to our dev numbers.
PAPER = {
    "aspect": {"micro_p": 0.6496, "micro_r": 0.6685, "micro_f1": 0.6589, "macro_f1": 0.6276},
    "aspect_polarity": {"micro_p": 0.6178, "micro_r": 0.6299, "micro_f1": 0.6238, "macro_f1": 0.4570},
}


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=["ml", "dl"], required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--confirm-test", action="store_true", help="required for --split test (run once, spec §6)")
    args = parser.parse_args()
    if args.split == "test" and not args.confirm_test:
        parser.error("test is evaluated once with frozen configs (spec §6); pass --confirm-test")

    tag = f"{args.split}_{args.system}"
    records = load_jsonl(PROCESSED / f"{args.split}.jsonl")
    texts = [r["text"] for r in records]
    gold = [[tuple(s) for s in r["spans"]] for r in records]

    t0 = time.perf_counter()
    stage1 = predict_spans(texts, args.system)
    pipeline = predict_polarity(texts, stage1, args.system)
    oracle = predict_polarity(texts, gold, args.system)
    seconds = time.perf_counter() - t0
    print(f"predicted {len(texts)} comments in {seconds:.1f}s")
    write_jsonl(CHECKPOINTS / "predictions" / f"{args.system}_{args.split}.jsonl", [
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

    path = save_run(
        f"eval_{args.system}_{args.split}",
        {"system": args.system, "split": args.split, "seconds": round(seconds, 1)},
        {"stage1": s1, "stage1_confusion": {"labels": asp_labels, "matrix": asp_matrix},
         "stage2_oracle": {**s2, "confusion": {"labels": pol_labels, "matrix": pol_matrix}},
         "stage2_table": s2_rows, "triple_oracle": t_oracle, "triple_pipeline": t_pipeline},
    )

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
