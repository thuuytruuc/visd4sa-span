"""End-to-end errors of one comment, each with a suggested type (spec §7.5, implementation plan Phase 9).

Spans are (start, end, "ASPECT#POLARITY"). Exact triple matches are not errors. The rest are paired in
this order, each step taking only spans no earlier step used:

1. same boundaries:            same aspect -> E-POL, different aspect -> E-ASP
2. overlap, same aspect:       E-BND (greedy one-to-one by largest overlap, as the partial metric does)
3. overlap, different aspect:  E-ASP, detail "boundary differs too"
4. gold left over -> E-MISS, prediction left over -> E-FP

An E-BND whose gold span has a boundary that is not an edge of the units the system tags in inference mode
(syllable tokens for the CRF, words for PhoBERT) is suggested as E-TOK instead: no tagger over those units
could have got it exact. E-ANN (suspected gold error) is left to the hand labelling.

Each paired error costs one false positive and one false negative, so per comment
  pairs + E-MISS = gold - exact matches  and  pairs + E-FP = predicted - exact matches.
"""
from collections import Counter
from typing import NamedTuple, Sequence

from src.eval.span_metrics import greedy_match

TYPES = ("E-BND", "E-ASP", "E-POL", "E-MISS", "E-FP", "E-TOK")


class Error(NamedTuple):
    type: str
    gold: tuple | None  # (start, end, "ASPECT#POLARITY")
    pred: tuple | None
    detail: str = ""


def _aspect(span) -> str:
    return span[2].split("#")[0]


def _without(spans: list[tuple], matched: Counter) -> list[tuple]:
    """`spans` less the matched ones (as many copies as `matched` counts), in their order."""
    left, out = matched.copy(), []
    for s in spans:
        if left[s]:
            left[s] -= 1
        else:
            out.append(s)
    return out


def classify(gold: Sequence, pred: Sequence, unit_edges: set[int] | None = None) -> list[Error]:
    """The errors of one comment. `unit_edges`: the character offsets where the system's units start or end."""
    gold, pred = [tuple(s) for s in gold], [tuple(s) for s in pred]
    exact = Counter(gold) & Counter(pred)
    rest_gold, rest_pred = _without(gold, exact), _without(pred, exact)

    errors = []
    # 1. same boundaries, different label
    used_p = set()
    unpaired_gold = []
    for g in rest_gold:
        pi = next((i for i, p in enumerate(rest_pred) if i not in used_p and p[:2] == g[:2]), None)
        if pi is None:
            unpaired_gold.append(g)
            continue
        used_p.add(pi)
        p = rest_pred[pi]
        errors.append(Error("E-POL" if _aspect(g) == _aspect(p) else "E-ASP", g, p))
    rest_gold, rest_pred = unpaired_gold, [p for i, p in enumerate(rest_pred) if i not in used_p]

    # 2. overlapping, same aspect; 3. overlapping, different aspect
    for same_aspect in (True, False):
        pairs = greedy_match([(g[0], g[1], _aspect(g)) for g in rest_gold],
                             [(p[0], p[1], _aspect(p)) for p in rest_pred], same_label=same_aspect)
        for gi, pi in pairs:
            g, p = rest_gold[gi], rest_pred[pi]
            if same_aspect:
                reachable = unit_edges is None or (g[0] in unit_edges and g[1] in unit_edges)
                errors.append(Error("E-BND" if reachable else "E-TOK", g, p,
                                    "" if reachable else "a gold boundary falls inside a unit"))
            else:
                errors.append(Error("E-ASP", g, p, "boundary differs too"))
        paired_g, paired_p = {gi for gi, _ in pairs}, {pi for _, pi in pairs}
        rest_gold = [g for i, g in enumerate(rest_gold) if i not in paired_g]
        rest_pred = [p for i, p in enumerate(rest_pred) if i not in paired_p]

    errors += [Error("E-MISS", g, None) for g in rest_gold]
    errors += [Error("E-FP", None, p) for p in rest_pred]
    return errors
