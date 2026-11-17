"""Error analysis on dev (spec §7.5): every end-to-end error of a system, typed, and a fixed sample to label by hand.

Reads the dev pipeline predictions 06_evaluate.py wrote (checkpoints/predictions/ml_dev.jsonl, or
dl_dev_<seed>.jsonl for PhoBERT) and first checks that they give the exact triple counts recorded in
reports/results/eval_{ml_dev,dl_dev_<seed>}.json, so the errors are those of the reported dev numbers.

Each error gets a suggested type (src/eval/errors.py). Writes:
- reports/results/errors_ml_dev.json or errors_dl_dev_<seed>.json: the count of every type over all dev errors
  (no dataset text).
- reports/tables/dev_error_types.{csv,tex}: those counts for SYS-ML and for SYS-DL seed 42 (TABLE_DL_SEED, the
  demo's), whichever have a results file. Another --model-seed writes its own results and sample only.
- reports/errors/dev_errors_ml.csv or dev_errors_dl_<seed>.csv: `--n` errors sampled with `--seed`, with the comment
  text and an
  empty `manual_type` column for the hand labelling (adds E-TOK and E-ANN where relevant). It quotes the
  dataset, which has no license, so it is git-ignored and never committed (spec §3.1).

Dev only: test is never used for analysis (spec §7.5).
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.validate import load_jsonl  # noqa: E402
from src.eval.errors import TYPES, classify  # noqa: E402
from src.eval.span_metrics import triple_scores  # noqa: E402
from src.eval.tables import write_table  # noqa: E402
from src.utils import RESULTS_DIR, ROOT, file_sha256, save_run  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
PREDICTIONS = ROOT / "checkpoints" / "predictions"
ERRORS = ROOT / "reports" / "errors"
TABLES = ROOT / "reports" / "tables"
SYSTEMS = {"ml": "SYS-ML (CRF + LR)", "dl": "SYS-DL (PhoBERT)"}
TABLE_DL_SEED = 42  # the SYS-DL seed in dev_error_types and the report: the demo's
FIELDS = ["id", "suggested_type", "manual_type", "detail", "gold_label", "gold_span", "gold_text",
          "pred_label", "pred_span", "pred_text", "text"]  # the sample CSV's columns, written even with no errors


def unit_edges(rec: dict, system: str) -> set[int]:
    """Offsets where the units a system tags in inference mode start or end: syllables (CRF), words (PhoBERT)."""
    tokens = rec["infer"]["tokens"]
    groups = [[i] for i in range(len(tokens))] if system == "ml" else rec["infer"]["words"]
    return {p for g in groups for p in (tokens[g[0]][1], tokens[g[-1]][2])}


def all_errors(records: list[dict], predicted: dict[str, list], system: str) -> list[dict]:
    rows = []
    for rec in records:
        for err in classify(rec["spans"], predicted[rec["id"]], unit_edges(rec, system)):
            row = {"id": rec["id"], "suggested_type": err.type, "manual_type": "", "detail": err.detail}
            for side, span in (("gold", err.gold), ("pred", err.pred)):
                row[f"{side}_label"] = span[2] if span else ""
                row[f"{side}_span"] = f"{span[0]}-{span[1]}" if span else ""
                row[f"{side}_text"] = rec["text"][span[0]:span[1]] if span else ""
            row["text"] = rec["text"]
            rows.append(row)
    return rows


def type_table(results: dict[str, dict]) -> list[dict]:
    rows = []
    for t in TYPES:
        row = {"type": t}
        for system, counts in results.items():
            total = sum(counts.values())
            row[f"{system.upper()} errors"] = str(counts.get(t, 0))
            row[f"{system.upper()} share"] = counts.get(t, 0) / total if total else 0.0
        rows.append(row)
    total = {"type": "total"}
    for system, counts in results.items():
        total[f"{system.upper()} errors"] = str(sum(counts.values()))
        total[f"{system.upper()} share"] = 1.0
    return rows + [total]


def run_name(system: str, model_seed: int) -> str:
    """The predictions and eval record a run reads: ml_dev, or dl_dev_<seed> for PhoBERT."""
    return "ml_dev" if system == "ml" else f"dl_dev_{model_seed}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", choices=list(SYSTEMS), required=True)
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42, help="sampling seed")
    parser.add_argument("--model-seed", type=int, default=None,
                        help="SYS-DL: which seed's predictions (default 42, the demo's)")
    args = parser.parse_args()
    if args.system == "ml" and args.model_seed is not None:
        parser.error("--model-seed needs --system dl: SYS-ML has one deterministic model")
    if args.model_seed is None:
        args.model_seed = TABLE_DL_SEED

    name = run_name(args.system, args.model_seed)
    pred_path = PREDICTIONS / f"{name}.jsonl"
    if not pred_path.exists():
        sys.exit(f"{pred_path.relative_to(ROOT)} is missing: 06_evaluate.py --system {args.system} --split dev writes it"
                 + ("" if args.system == "ml" else "; copy it from the machine that evaluated SYS-DL on dev"))
    records = load_jsonl(PROCESSED / "dev.jsonl")
    predicted = {r["id"]: [tuple(s) for s in r["pipeline"]] for r in load_jsonl(pred_path)}
    if set(predicted) != {r["id"] for r in records}:
        sys.exit(f"{pred_path.name} does not cover exactly the dev comments")

    recorded = json.loads((RESULTS_DIR / f"eval_{name}.json").read_text(encoding="utf-8"))
    want = recorded["metrics"]["triple_pipeline"]["exact"]["micro"]
    got = triple_scores([r["spans"] for r in records], [predicted[r["id"]] for r in records])["exact"]["micro"]
    if (got["tp"], got["pred"], got["gold"]) != (want["tp"], want["pred"], want["gold"]):
        sys.exit(f"{pred_path.name} gives tp/pred/gold {got['tp']}/{got['pred']}/{got['gold']} but eval_{name}.json "
                 f"recorded {want['tp']}/{want['pred']}/{want['gold']}: not the predictions behind the dev numbers")

    errors = all_errors(records, predicted, args.system)
    counts = Counter(e["suggested_type"] for e in errors)
    print(f"{SYSTEMS[args.system]}: {len(errors)} dev errors | " + " ".join(f"{t} {counts.get(t, 0)}" for t in TYPES))

    sample = sorted(random.Random(args.seed).sample(range(len(errors)), min(args.n, len(errors))))
    ERRORS.mkdir(parents=True, exist_ok=True)
    out = ERRORS / ("dev_errors_ml.csv" if args.system == "ml" else f"dev_errors_dl_{args.model_seed}.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(errors[i] for i in sample)

    path = save_run(f"errors_{name}",
                    {"system": args.system, "predictions": pred_path.relative_to(ROOT).as_posix(),
                     "predictions_sha256": file_sha256(pred_path), "recorded_in": f"eval_{name}.json",
                     "sample_n": len(sample), "sample_seed": args.seed},
                    {"errors": len(errors), "suggested_types": {t: counts.get(t, 0) for t in TYPES},
                     "sample_suggested_types": dict(Counter(errors[i]["suggested_type"] for i in sample))})

    results = {}
    for system in SYSTEMS:
        p = RESULTS_DIR / f"errors_{run_name(system, TABLE_DL_SEED)}.json"
        if p.exists():
            results[system] = json.loads(p.read_text(encoding="utf-8"))["metrics"]["suggested_types"]
    write_table(type_table(results), TABLES / "dev_error_types",
                "Dev end-to-end errors by suggested type (pipeline, all errors); share of each system's errors")
    print(f"wrote {out.relative_to(ROOT)} ({len(sample)} sampled, git-ignored), {path.relative_to(ROOT)} "
          "and reports/tables/dev_error_types.{csv,tex}")


if __name__ == "__main__":
    main()
