"""Aspect x aspect (+ no-span) and 3x3 polarity confusion matrices (spec §7.1, §7.2).

Rows are gold, columns are predictions.
"""
from typing import Iterable, Sequence

from src.data.validate import ASPECTS, POLARITIES
from src.eval.span_metrics import greedy_match, strip_polarity

NO_SPAN = "NO_SPAN"


def aspect_confusion(gold_docs: Iterable[Sequence], pred_docs: Iterable[Sequence]) -> tuple[list[str], list[list[int]]]:
    """Aspect confusion over overlapping span pairs, plus a NO_SPAN row and column.

    Gold and predicted spans are paired one-to-one by largest overlap regardless of aspect
    (same-aspect pairs first, so a correct span is never stolen by a wrong-aspect neighbour).
    An unpaired gold span is a miss (gold aspect, NO_SPAN); an unpaired prediction is a false
    positive (NO_SPAN, predicted aspect). The NO_SPAN x NO_SPAN cell stays 0.
    """
    labels = [*ASPECTS, NO_SPAN]
    index = {lab: i for i, lab in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for gold, pred in zip(strip_polarity(gold_docs), strip_polarity(pred_docs)):
        pairs = greedy_match(gold, pred, same_label=True)
        used_g = {g for g, _ in pairs}
        used_p = {p for _, p in pairs}
        rest_g = [i for i in range(len(gold)) if i not in used_g]
        rest_p = [i for i in range(len(pred)) if i not in used_p]
        for gi, pi in greedy_match([gold[i] for i in rest_g], [pred[i] for i in rest_p], same_label=False):
            pairs.append((rest_g[gi], rest_p[pi]))
        for gi, pi in pairs:
            matrix[index[gold[gi][2]]][index[pred[pi][2]]] += 1
        used_g = {g for g, _ in pairs}
        used_p = {p for _, p in pairs}
        for gi, g in enumerate(gold):
            if gi not in used_g:
                matrix[index[g[2]]][index[NO_SPAN]] += 1
        for pi, p in enumerate(pred):
            if pi not in used_p:
                matrix[index[NO_SPAN]][index[p[2]]] += 1
    return labels, matrix


def polarity_confusion(gold: Sequence[str], pred: Sequence[str]) -> tuple[list[str], list[list[int]]]:
    labels = list(POLARITIES)
    index = {lab: i for i, lab in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for g, p in zip(gold, pred, strict=True):
        matrix[index[g]][index[p]] += 1
    return labels, matrix
