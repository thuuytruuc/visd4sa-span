"""Span metrics and confusion matrices on small cases computed by hand."""
import pytest

from src.data.to_bio import spans_to_bio
from src.data.tokenize import tokenize
from src.eval.confusion import NO_SPAN, aspect_confusion, polarity_confusion
from src.eval.span_metrics import (
    greedy_match, polarity_scores, seqeval_scores, span_scores, stage1_scores, token_accuracy, triple_scores,
)

GOLD = [[(0, 5, "A"), (10, 15, "B")]]
PRED = [[(0, 5, "A"), (10, 14, "B"), (20, 25, "A")]]


def test_exact():
    m = span_scores(GOLD, PRED, "exact")["micro"]
    assert (m["tp"], m["pred"], m["gold"]) == (1, 3, 2)
    assert m["precision"] == pytest.approx(1 / 3)
    assert m["recall"] == pytest.approx(1 / 2)
    assert m["f1"] == pytest.approx(0.4)


def test_partial():
    m = span_scores(GOLD, PRED, "partial")["micro"]
    assert m["tp"] == 2
    assert m["f1"] == pytest.approx(2 * (2 / 3) * 1 / (2 / 3 + 1))


def test_partial_needs_same_label_and_real_overlap():
    gold = [[(0, 5, "A")]]
    assert span_scores(gold, [[(0, 5, "B")]], "partial")["micro"]["tp"] == 0
    assert span_scores(gold, [[(5, 9, "A")]], "partial")["micro"]["tp"] == 0  # touching, no overlap
    assert span_scores(gold, [[(4, 9, "A")]], "partial")["micro"]["tp"] == 1


def test_partial_is_one_to_one():
    # one gold, two predictions inside it: only one may match
    m = span_scores([[(0, 10, "A")]], [[(0, 4, "A"), (5, 10, "A")]], "partial")["micro"]
    assert (m["tp"], m["precision"], m["recall"]) == (1, 0.5, 1.0)
    # two gold, one prediction covering both
    m = span_scores([[(0, 4, "A"), (5, 10, "A")]], [[(0, 10, "A")]], "partial")["micro"]
    assert (m["tp"], m["precision"], m["recall"]) == (1, 1.0, 0.5)


def test_greedy_takes_largest_overlap_first():
    gold = [(0, 10, "A"), (8, 20, "A")]
    pred = [(5, 12, "A"), (9, 11, "A")]  # p0: 5 with g0, 4 with g1; p1: 1 with g0, 2 with g1
    assert greedy_match(gold, pred) == [(0, 0), (1, 1)]
    # p0 is closest to g1, so g0 can only take p1
    assert greedy_match([(0, 10, "A"), (3, 20, "A")], [(4, 15, "A"), (0, 2, "A")]) == [(0, 1), (1, 0)]


def test_micro_vs_macro():
    gold = [[(0, 1, "A"), (2, 3, "A"), (4, 5, "A"), (6, 7, "B")]]
    pred = [[(0, 1, "A"), (2, 3, "A"), (4, 5, "A"), (8, 9, "B")]]
    s = span_scores(gold, pred, "exact")
    assert s["micro"]["f1"] == pytest.approx(0.75)
    assert s["macro_f1"] == pytest.approx(0.5)
    assert span_scores(gold, pred, "exact", labels=("A", "B", "C"))["macro_f1"] == pytest.approx(1 / 3)


def test_micro_pools_documents():
    gold = [[(0, 5, "A")], [(0, 5, "A")]]
    pred = [[(0, 5, "A")], []]
    assert span_scores(gold, pred)["micro"]["f1"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        span_scores(gold, pred[:1])


def test_stage1_ignores_polarity_triple_does_not():
    gold = [[[0, 5, "BATTERY#POSITIVE"]]]
    pred = [[[0, 5, "BATTERY#NEGATIVE"]]]
    s1 = stage1_scores(gold, pred)
    assert s1["exact"]["micro"]["f1"] == 1.0
    assert s1["exact"]["macro_f1"] == pytest.approx(1 / 10)
    t = triple_scores(gold, pred)
    assert t["exact"]["micro"]["f1"] == 0.0
    assert len(t["exact"]["per_label"]) == 30


def test_token_accuracy():
    assert token_accuracy([["B-A", "I-A", "O"]], [["B-A", "O", "O"]]) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        token_accuracy([["O"]], [["O", "O"]])


def test_seqeval_matches_exact_on_same_tokens():
    text = "pin trâu camera đẹp màn hình xấu"
    gold = [(0, 8, "BATTERY"), (9, 19, "CAMERA")]
    pred = [(0, 8, "BATTERY"), (9, 15, "CAMERA"), (20, 28, "SCREEN")]
    cuts = [p for s, e, _ in gold + pred for p in (s, e)]
    tokens = tokenize(text, cut_points=cuts)
    sq = seqeval_scores([spans_to_bio(tokens, gold)], [spans_to_bio(tokens, pred)])
    ex = span_scores([gold], [pred])["micro"]
    assert sq["f1"] == pytest.approx(ex["f1"]) == pytest.approx(0.4)


def test_polarity_scores():
    gold = ["POSITIVE", "POSITIVE", "NEGATIVE", "NEUTRAL"]
    pred = ["POSITIVE", "NEGATIVE", "NEGATIVE", "POSITIVE"]
    s = polarity_scores(gold, pred)
    assert s["accuracy"] == 0.5
    assert s["per_class"]["POSITIVE"]["f1"] == pytest.approx(0.5)
    assert s["per_class"]["NEGATIVE"]["f1"] == pytest.approx(2 / 3)
    assert s["per_class"]["NEUTRAL"]["f1"] == 0.0
    assert s["macro_f1"] == pytest.approx((0.5 + 2 / 3) / 3)


def _cell(labels, matrix, g, p):
    return matrix[labels.index(g)][labels.index(p)]


def test_aspect_confusion():
    gold = [[(0, 5, "BATTERY#POSITIVE"), (10, 15, "CAMERA#POSITIVE"), (20, 25, "PRICE#NEGATIVE")]]
    pred = [[(0, 5, "BATTERY#NEGATIVE"), (11, 15, "SCREEN#POSITIVE"), (30, 35, "DESIGN#POSITIVE")]]
    labels, m = aspect_confusion(gold, pred)
    assert labels[-1] == NO_SPAN and len(labels) == 11
    assert _cell(labels, m, "BATTERY", "BATTERY") == 1
    assert _cell(labels, m, "CAMERA", "SCREEN") == 1
    assert _cell(labels, m, "PRICE", NO_SPAN) == 1
    assert _cell(labels, m, NO_SPAN, "DESIGN") == 1
    assert sum(map(sum, m)) == 4


def test_aspect_confusion_keeps_correct_pair():
    # the wrong-aspect prediction overlaps more, but the same-aspect pair is taken first
    labels, m = aspect_confusion([[(0, 10, "BATTERY")]], [[(0, 9, "CAMERA"), (2, 5, "BATTERY")]])
    assert _cell(labels, m, "BATTERY", "BATTERY") == 1
    assert _cell(labels, m, NO_SPAN, "CAMERA") == 1
    assert sum(map(sum, m)) == 2


def test_polarity_confusion():
    labels, m = polarity_confusion(["POSITIVE", "NEUTRAL", "NEUTRAL"], ["POSITIVE", "NEGATIVE", "NEUTRAL"])
    assert labels == ["POSITIVE", "NEGATIVE", "NEUTRAL"]
    assert m == [[1, 0, 0], [0, 0, 0], [0, 1, 1]]
