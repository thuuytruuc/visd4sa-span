"""Exact/partial span F1 (micro/macro), greedy 1-1 matching, triple F1 (spec §7).

A span is (start, end, label) in character offsets on the raw text. The label is an aspect
("BATTERY") for stage 1 or "ASPECT#POLARITY" for end-to-end (triple) scores; `stage1_scores`
strips the polarity itself. Every function takes one list of spans per comment.

Macro scores are the unweighted mean of per-label F1 over `labels` (10 aspects or 30 labels).
A label with no gold and no predicted span has F1 0 and still counts in the mean, as in
scikit-learn's default; pass `labels=None` to average only over labels that occur.
"""
from collections import Counter
from typing import Iterable, Sequence

from src.data.validate import ASPECTS, LABELS, POLARITIES

Span = Sequence  # (start, end, label)

LABELS_30 = tuple(sorted(LABELS))


def overlap(a: Span, b: Span) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def greedy_match(gold: Sequence[Span], pred: Sequence[Span], same_label: bool = True) -> list[tuple[int, int]]:
    """One-to-one (gold index, pred index) pairs, taken greedily by largest character overlap.

    Pairs need overlap >= 1 and, if `same_label`, the same label. Ties go to the pair with the
    smaller gold index, then the smaller pred index, so the result is deterministic.
    """
    candidates = sorted(
        (-overlap(g, p), gi, pi)
        for gi, g in enumerate(gold) for pi, p in enumerate(pred)
        if overlap(g, p) > 0 and (not same_label or g[2] == p[2])
    )
    used_g, used_p, pairs = set(), set(), []
    for _, gi, pi in candidates:
        if gi not in used_g and pi not in used_p:
            used_g.add(gi)
            used_p.add(pi)
            pairs.append((gi, pi))
    return sorted(pairs)


def _matched_labels(gold: Sequence[Span], pred: Sequence[Span], mode: str) -> list[str]:
    if mode == "exact":
        hits = Counter((s, e, lab) for s, e, lab in gold) & Counter((s, e, lab) for s, e, lab in pred)
        return [lab for (_, _, lab), n in hits.items() for _ in range(n)]
    if mode == "partial":
        return [gold[gi][2] for gi, _ in greedy_match(gold, pred)]
    raise ValueError(f"unknown mode {mode!r}")


def prf(tp: int, n_pred: int, n_gold: int) -> dict:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "pred": n_pred, "gold": n_gold}


def span_scores(
    gold_docs: Iterable[Sequence[Span]],
    pred_docs: Iterable[Sequence[Span]],
    mode: str = "exact",
    labels: Sequence[str] | None = None,
) -> dict:
    """Micro P/R/F1, macro F1 and per-label scores for `mode` "exact" or "partial"."""
    tp, n_gold, n_pred = Counter(), Counter(), Counter()
    gold_docs, pred_docs = list(gold_docs), list(pred_docs)
    if len(gold_docs) != len(pred_docs):
        raise ValueError(f"{len(gold_docs)} gold documents vs {len(pred_docs)} predicted")
    for gold, pred in zip(gold_docs, pred_docs):
        gold = [tuple(s) for s in gold]
        pred = [tuple(s) for s in pred]
        tp.update(_matched_labels(gold, pred, mode))
        n_gold.update(lab for *_, lab in gold)
        n_pred.update(lab for *_, lab in pred)
    if labels is None:
        labels = sorted(set(n_gold) | set(n_pred))
    per_label = {lab: prf(tp[lab], n_pred[lab], n_gold[lab]) for lab in labels}
    micro = prf(sum(tp.values()), sum(n_pred.values()), sum(n_gold.values()))
    macro_f1 = sum(v["f1"] for v in per_label.values()) / len(per_label) if per_label else 0.0
    return {"micro": micro, "macro_f1": macro_f1, "per_label": per_label}


def strip_polarity(docs: Iterable[Sequence[Span]]) -> list[list[tuple]]:
    return [[(s, e, lab.split("#")[0]) for s, e, lab in doc] for doc in docs]


def stage1_scores(gold_docs, pred_docs) -> dict:
    """Stage 1 (span + aspect): exact and partial, macro over the 10 aspects."""
    gold, pred = strip_polarity(gold_docs), strip_polarity(pred_docs)
    return {mode: span_scores(gold, pred, mode, ASPECTS) for mode in ("exact", "partial")}


def triple_scores(gold_docs, pred_docs) -> dict:
    """End-to-end (span + aspect + polarity): exact and partial, macro over the 30 labels."""
    gold, pred = list(gold_docs), list(pred_docs)
    return {mode: span_scores(gold, pred, mode, LABELS_30) for mode in ("exact", "partial")}


def token_accuracy(gold_tags: Iterable[Sequence[str]], pred_tags: Iterable[Sequence[str]]) -> float:
    total = correct = 0
    for gold, pred in zip(gold_tags, pred_tags):
        if len(gold) != len(pred):
            raise ValueError("tag sequences differ in length")
        total += len(gold)
        correct += sum(g == p for g, p in zip(gold, pred))
    return correct / total if total else 0.0


def seqeval_scores(gold_tags: Sequence[Sequence[str]], pred_tags: Sequence[Sequence[str]]) -> dict:
    """Token-level BIO cross-check with seqeval (strict IOB2). Equals exact stage-1 micro F1
    when both sides use the same tokens and the predicted tags are already repaired."""
    from seqeval.metrics import f1_score, precision_score, recall_score
    from seqeval.scheme import IOB2

    kw = {"mode": "strict", "scheme": IOB2, "zero_division": 0}
    gold, pred = [list(t) for t in gold_tags], [list(t) for t in pred_tags]
    return {
        "precision": precision_score(gold, pred, **kw),
        "recall": recall_score(gold, pred, **kw),
        "f1": f1_score(gold, pred, **kw),
    }


def polarity_scores(gold: Sequence[str], pred: Sequence[str]) -> dict:
    """Stage 2: accuracy, per-class P/R/F1 and macro F1 over the 3 polarities."""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    p, r, f, n = precision_recall_fscore_support(gold, pred, labels=list(POLARITIES), zero_division=0)
    per_class = {
        pol: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(n[i])}
        for i, pol in enumerate(POLARITIES)
    }
    return {
        "accuracy": float(accuracy_score(gold, pred)) if len(gold) else 0.0,
        "macro_f1": sum(v["f1"] for v in per_class.values()) / len(per_class),
        "per_class": per_class,
    }
