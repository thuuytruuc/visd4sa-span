"""Train stage 2 (polarity per span): majority baseline, LR + TF-IDF (SYS-ML) or PhoBERT (SYS-DL). Spec §5.5.

Trains on gold train spans and scores on gold dev spans (E2). For LR, every C x class_weight
config of the grid is scored; the best by dev macro-F1 is saved. NEUTRAL recall is recorded for
every config, since the class_weight half of the grid is also E6. The TF-IDF features are fit once
and shared by every config; only the classifier changes. Each LR row records its iteration count
and whether it converged, and the run records which selected values sit on the edge of the grid.

Writes checkpoints/{majority,lr}.joblib and reports/results/e2_{model}_dev.json.
"""
import argparse
import sys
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
from src.features.tfidf import make_features, span_inputs  # noqa: E402
from src.models import linear  # noqa: E402
from src.utils import ROOT, grid_edges, save_run, set_seed  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
CHECKPOINTS = ROOT / "checkpoints"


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["majority", "lr", "phobert"], required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="use only the first N training comments (debug runs)")
    args = parser.parse_args()
    if args.model == "phobert":
        raise NotImplementedError("PhoBERT sequence classification is Phase 7")

    config = yaml.safe_load(Path(args.config).read_text())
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
