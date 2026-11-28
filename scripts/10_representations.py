"""Representation comparison with the classifier held fixed (spec §4.3, §5.4): step 2 on gold dev spans.

E2 compares R2 + LR with fine-tuned PhoBERT, so the representation and the classifier change together. Here the
classifier is always the same logistic regression (C chosen on dev by macro-F1 over the lr.yaml grid, unweighted,
as E2 selected), every input carries the same one-hot aspect, and only the span representation changes:

- bow: the n-grams of R2 (syllable 1-2 grams, char_wb 2-5 grams with min_df 2), as binary presence, no IDF weighting;
- tfidf: R2 itself (src/features/tfidf.py); its row must equal E2's LR, which the script checks;
- phobert_frozen: R3 without fine-tuning: vinai/phobert-base encodes the pair `<s> aspect </s></s> span </s>` (the
  step-2 input of SYS-DL), and the last layer is mean-pooled over the non-padding tokens; standardised before LR.

Train spans fit everything; dev spans are scored. Test is never used. The embeddings are cached in
checkpoints/repr_phobert_frozen.npz, keyed by the data and model, since they take minutes on the laptop CPU.
Writes reports/results/repr_lr_dev.json and reports/tables/dev_repr_lr.{csv,tex}.
"""
import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import yaml
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.validate import load_jsonl  # noqa: E402
from src.eval.span_metrics import polarity_scores  # noqa: E402
from src.eval.tables import write_table  # noqa: E402
from src.features.tfidf import _aspects, _texts, make_features, span_inputs, syllables  # noqa: E402
from src.models import linear  # noqa: E402
from src.utils import RESULTS_DIR, ROOT, file_sha256, get_device, save_run, set_seed  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
CACHE = ROOT / "checkpoints" / "repr_phobert_frozen.npz"
TABLES = ROOT / "reports" / "tables"
LABELS = {"bow": "BoW n-grams (binary) + LR", "tfidf": "TF-IDF n-grams (R2) + LR",
          "phobert_frozen": "frozen PhoBERT, mean-pooled (R3) + LR"}


def make_bow() -> FeatureUnion:
    """R2's n-grams and aspect one-hot, as binary presence instead of TF-IDF."""
    return FeatureUnion([
        ("syllable", Pipeline([("select", FunctionTransformer(_texts)), ("bow", CountVectorizer(
            tokenizer=syllables, token_pattern=None, lowercase=True, ngram_range=(1, 2), binary=True))])),
        ("char", Pipeline([("select", FunctionTransformer(_texts)), ("bow", CountVectorizer(
            analyzer="char_wb", lowercase=True, ngram_range=(2, 5), min_df=2, binary=True))])),
        ("aspect", Pipeline([("select", FunctionTransformer(_aspects)), ("onehot", OneHotEncoder(handle_unknown="ignore"))])),
    ])


def mean_pool(hidden, mask):
    """Mean of the token vectors where mask is 1 (batch x length x dim, batch x length) -> batch x dim."""
    mask = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)


def embed(pairs: list[tuple[str, str]], model_name: str, batch_size: int, max_length: int) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]))  # similar lengths per batch: less padding
    out = np.zeros((len(pairs), model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            enc = tokenizer([pairs[i][0] for i in batch], [pairs[i][1] for i in batch], padding=True,
                            truncation="only_second", max_length=max_length, return_tensors="pt").to(device)
            hidden = model(**enc).last_hidden_state
            out[batch] = mean_pool(hidden, enc["attention_mask"]).float().cpu().numpy()
    return out


def gold_pairs(records: list[dict]) -> list[tuple[str, str]]:
    from src.models.phobert_seq import pair_inputs
    return [p for rec in records for p in pair_inputs(rec, rec["spans"])]


def frozen_features(train: list[dict], dev: list[dict], model_name: str, batch_size: int, max_length: int):
    key = hashlib.sha256(json.dumps([file_sha256(PROCESSED / "train.jsonl"), file_sha256(PROCESSED / "dev.jsonl"),
                                     model_name, max_length, "mean"]).encode()).hexdigest()
    if CACHE.exists():
        cached = np.load(CACHE)
        if str(cached["key"]) == key:
            print(f"embeddings from {CACHE.relative_to(ROOT)}")
            return cached["train"], cached["dev"], key, True
    t0 = time.perf_counter()
    E_train = embed(gold_pairs(train), model_name, batch_size, max_length)
    E_dev = embed(gold_pairs(dev), model_name, batch_size, max_length)
    print(f"embedded {len(E_train)} + {len(E_dev)} spans in {time.perf_counter() - t0:.0f}s")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, key=key, train=E_train, dev=E_dev)
    return E_train, E_dev, key, False


def aspect_onehot(X_train, X_dev):
    enc = OneHotEncoder(handle_unknown="ignore").fit(_aspects(X_train))
    return enc.transform(_aspects(X_train)), enc.transform(_aspects(X_dev))


def select_lr(F_train, y_train, F_dev, y_dev, Cs, seed: int) -> dict:
    """Unweighted LR for each C; the best by dev macro-F1, with the whole grid."""
    grid, best = [], None
    for C in Cs:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf = linear.make_lr_classifier(C=C, class_weight=None, seed=seed).fit(F_train, y_train)
        s = polarity_scores(y_dev, list(clf.predict(F_dev)))
        n_iter = int(max(clf.n_iter_))
        grid.append({"C": C, "accuracy": s["accuracy"], "macro_f1": s["macro_f1"], "converged": n_iter < clf.max_iter})
        if best is None or s["macro_f1"] > best["dev"]["macro_f1"]:
            best = {"C": C, "dev": s}
    return {**best, "grid": grid}


def table_rows(results: dict, n_features: dict, phobert_ft: dict | None) -> list[dict]:
    rows = []
    for name, r in results.items():
        s = r["dev"]
        rows.append({"representation": LABELS[name], "features": str(n_features[name]), "C": str(r["C"]),
                     "accuracy": s["accuracy"], "macro F1": s["macro_f1"],
                     "NEUTRAL F1": s["per_class"]["NEUTRAL"]["f1"]})
    if phobert_ft is not None:
        rows.append({"representation": "fine-tuned PhoBERT (E2, not LR)", "features": "", "C": "",
                     **{k: f"{100 * phobert_ft[k]['mean']:.2f} ± {100 * phobert_ft[k]['std']:.2f}"
                        for k in ("accuracy", "macro F1", "NEUTRAL F1")}})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lr-config", default=str(ROOT / "configs" / "lr.yaml"))
    parser.add_argument("--model", default="vinai/phobert-base")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.lr_config).read_text(encoding="utf-8"))
    seed = config["seed"]
    set_seed(seed)
    train, dev = load_jsonl(PROCESSED / "train.jsonl"), load_jsonl(PROCESSED / "dev.jsonl")
    X_train = [x for r in train for x in span_inputs(r["text"], r["spans"])]
    X_dev = [x for r in dev for x in span_inputs(r["text"], r["spans"])]
    y_train = [lab.split("#")[1] for r in train for *_, lab in r["spans"]]
    y_dev = [lab.split("#")[1] for r in dev for *_, lab in r["spans"]]
    print(f"{len(X_train)} train / {len(X_dev)} dev gold spans")

    features = {}
    for name, make in (("bow", make_bow), ("tfidf", make_features)):
        f = make()
        features[name] = (f.fit_transform(X_train), f.transform(X_dev))
    E_train, E_dev, key, cached = frozen_features(train, dev, args.model, args.batch_size, args.max_length)
    scaler = StandardScaler().fit(E_train)
    A_train, A_dev = aspect_onehot(X_train, X_dev)
    features["phobert_frozen"] = (sparse.hstack([scaler.transform(E_train), A_train]).tocsr(),
                                  sparse.hstack([scaler.transform(E_dev), A_dev]).tocsr())

    results, n_features = {}, {}
    for name, (F_train, F_dev) in features.items():
        results[name] = select_lr(F_train, y_train, F_dev, y_dev, config["C"], seed)
        n_features[name] = F_train.shape[1]
        s = results[name]["dev"]
        print(f"{LABELS[name]:40} C {results[name]['C']:<5} acc {s['accuracy']:.4f} macro-F1 {s['macro_f1']:.4f} "
              f"NEUTRAL F1 {s['per_class']['NEUTRAL']['f1']:.4f} ({n_features[name]} features)")

    e2 = json.loads((RESULTS_DIR / "e2_lr_dev.json").read_text(encoding="utf-8"))
    e2_unweighted = {row["C"]: row["macro_f1"] for row in e2["metrics"]["grid"] if row["class_weight"] is None}
    mismatched = [row["C"] for row in results["tfidf"]["grid"] if abs(e2_unweighted[row["C"]] - row["macro_f1"]) > 1e-9]
    if mismatched:
        sys.exit(f"the TF-IDF row does not reproduce E2's LR (e2_lr_dev.json) at C = {mismatched}: R2 has changed")

    ft_path = RESULTS_DIR / "e2_phobert_dev.json"
    phobert_ft = None
    if ft_path.exists():
        summary = json.loads(ft_path.read_text(encoding="utf-8"))["metrics"]["summary"]
        phobert_ft = {"accuracy": summary["accuracy"], "macro F1": summary["macro F1"], "NEUTRAL F1": summary["NEUTRAL F1"]}
    write_table(table_rows(results, n_features, phobert_ft), TABLES / "dev_repr_lr",
                "Representations with the classifier fixed: logistic regression on gold dev spans, the aspect as a "
                "one-hot in every row; C chosen on dev. Last row: fine-tuned PhoBERT from E2, for reference")
    path = save_run("repr_lr_dev",
                    {"classifier": "LogisticRegression, unweighted", "C_grid": config["C"], "seed": seed,
                     "selection": "dev macro-F1 on gold spans", "phobert_model": args.model, "pooling": "mean, last layer",
                     "phobert_input": "<s> aspect words </s></s> segmented span </s>", "max_length": args.max_length,
                     "device": get_device(), "embedding_key": key, "embeddings_cached": cached,
                     "train_spans": len(X_train), "dev_spans": len(X_dev)},
                    {name: {"features": n_features[name], "C": r["C"], "grid": r["grid"], "dev": r["dev"]}
                     for name, r in results.items()})
    print(f"wrote {path.relative_to(ROOT)} and reports/tables/dev_repr_lr.{{csv,tex}}")


if __name__ == "__main__":
    main()
