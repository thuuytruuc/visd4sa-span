"""src/eval/errors.py and scripts/07_error_sample.py: error types of the dev analysis (spec §7.5)."""
import importlib.util
from collections import Counter
from pathlib import Path

import pytest

from src.data.validate import load_jsonl
from src.eval.errors import classify
from src.eval.span_metrics import triple_scores

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "data" / "processed" / "dev.jsonl"
PREDICTIONS = ROOT / "checkpoints" / "predictions"


def types(gold, pred, edges=None):
    return [(e.type, e.gold, e.pred) for e in classify(gold, pred, edges)]


def test_an_exact_triple_is_not_an_error():
    assert classify([(0, 3, "BATTERY#POSITIVE")], [(0, 3, "BATTERY#POSITIVE")]) == []


def test_same_span_wrong_polarity_or_aspect():
    assert types([(0, 3, "BATTERY#POSITIVE")], [(0, 3, "BATTERY#NEGATIVE")])[0][0] == "E-POL"
    assert types([(0, 3, "BATTERY#POSITIVE")], [(0, 3, "PERFORMANCE#POSITIVE")])[0][0] == "E-ASP"


def test_overlap_with_the_same_aspect_is_a_boundary_error():
    assert types([(0, 10, "SCREEN#POSITIVE")], [(0, 6, "SCREEN#NEGATIVE")]) == [
        ("E-BND", (0, 10, "SCREEN#POSITIVE"), (0, 6, "SCREEN#NEGATIVE"))]


def test_a_gold_boundary_inside_a_unit_is_suggested_as_tokenization():
    gold, pred = [(4, 10, "BATTERY#POSITIVE")], [(0, 10, "BATTERY#POSITIVE")]  # "tốtPin trâu": 4 is inside "tốtPin"
    assert types(gold, pred, edges={0, 6, 7, 10})[0][0] == "E-TOK"
    assert types(gold, pred, edges={0, 4, 6, 7, 10})[0][0] == "E-BND"


def test_overlap_with_another_aspect_and_boundary_is_an_aspect_error():
    err = classify([(0, 10, "BATTERY#POSITIVE")], [(2, 12, "PERFORMANCE#POSITIVE")])[0]
    assert (err.type, err.detail) == ("E-ASP", "boundary differs too")


def test_leftovers_are_misses_and_false_positives():
    assert [t for t, *_ in types([(0, 3, "PRICE#NEUTRAL")], [(5, 9, "GENERAL#POSITIVE")])] == ["E-MISS", "E-FP"]


def test_the_same_boundary_is_paired_before_overlaps():
    """A same-span prediction is the E-POL partner even when another prediction overlaps more."""
    gold = [(0, 10, "CAMERA#POSITIVE")]
    pred = [(0, 12, "CAMERA#POSITIVE"), (0, 10, "CAMERA#NEGATIVE")]
    assert [t for t, *_ in types(gold, pred)] == ["E-POL", "E-FP"]


def test_duplicate_spans_are_matched_once_each():
    gold = [(0, 3, "BATTERY#POSITIVE")] * 2
    assert [t for t, *_ in types(gold, gold[:1])] == ["E-MISS"]


def _check_counts(gold_docs, pred_docs):
    """Each paired error is one false positive and one false negative of the exact triple metric."""
    micro = triple_scores(gold_docs, pred_docs)["exact"]["micro"]
    counts = Counter(e.type for g, p in zip(gold_docs, pred_docs) for e in classify(g, p))
    pairs = sum(n for t, n in counts.items() if t not in ("E-MISS", "E-FP"))
    assert pairs + counts["E-MISS"] == micro["gold"] - micro["tp"]
    assert pairs + counts["E-FP"] == micro["pred"] - micro["tp"]


def test_errors_add_up_to_the_exact_triple_counts():
    gold = [[(0, 3, "BATTERY#POSITIVE"), (5, 9, "PRICE#NEUTRAL"), (10, 15, "SCREEN#NEGATIVE")], [(0, 4, "GENERAL#POSITIVE")]]
    pred = [[(0, 3, "BATTERY#NEGATIVE"), (10, 13, "SCREEN#NEGATIVE"), (20, 25, "CAMERA#POSITIVE")], []]
    _check_counts(gold, pred)


@pytest.mark.skipif(not (DEV.exists() and (PREDICTIONS / "ml_dev.jsonl").exists()), reason="dev data or predictions missing")
def test_errors_add_up_on_the_real_ml_dev_predictions():
    records = load_jsonl(DEV)
    predicted = {r["id"]: r["pipeline"] for r in load_jsonl(PREDICTIONS / "ml_dev.jsonl")}
    _check_counts([r["spans"] for r in records], [predicted[r["id"]] for r in records])


@pytest.fixture(scope="module")
def sampler():
    spec = importlib.util.spec_from_file_location("error_sample", ROOT / "scripts" / "07_error_sample.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_unit_edges_are_syllables_for_ml_and_words_for_dl(sampler):
    rec = {"infer": {"tokens": [["kiểu", 0, 4], ["dáng", 5, 9], ["đẹp", 10, 13]], "words": [[0, 1], [2]]}}
    assert sampler.unit_edges(rec, "ml") == {0, 4, 5, 9, 10, 13}
    assert sampler.unit_edges(rec, "dl") == {0, 9, 10, 13}


def test_type_table_has_a_row_per_type_and_a_total(sampler):
    rows = sampler.type_table({"ml": {"E-MISS": 3, "E-FP": 1}})
    assert [r["type"] for r in rows] == ["E-BND", "E-ASP", "E-POL", "E-MISS", "E-FP", "E-TOK", "total"]
    assert rows[3]["ML errors"] == "3" and rows[3]["ML share"] == 0.75 and rows[-1]["ML errors"] == "4"


def test_dl_runs_are_named_by_model_seed(sampler):
    assert [sampler.run_name("ml", 7), sampler.run_name("dl", 42), sampler.run_name("dl", 1234)] == [
        "ml_dev", "dl_dev_42", "dl_dev_1234"]


def test_error_rows_have_exactly_the_csv_columns(sampler):
    rec = {"id": "x", "text": "pin trâu quá", "spans": [[0, 8, "BATTERY#POSITIVE"]],
           "infer": {"tokens": [["pin", 0, 3], ["trâu", 4, 8], ["quá", 9, 12]], "words": [[0], [1], [2]]}}
    rows = sampler.all_errors([rec], {"x": [(0, 3, "BATTERY#POSITIVE"), (9, 12, "GENERAL#POSITIVE")]}, "ml")
    assert [r["suggested_type"] for r in rows] == ["E-BND", "E-FP"]
    assert all(list(r) == sampler.FIELDS for r in rows)


def test_model_seed_is_refused_for_sys_ml():
    import subprocess
    import sys

    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "07_error_sample.py"), "--system", "ml",
                          "--model-seed", "1234"], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 2 and "--model-seed needs --system dl" in out.stderr


@pytest.fixture(scope="module")
def sampler():
    spec = importlib.util.spec_from_file_location("error_sample", ROOT / "scripts" / "07_error_sample.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_manual_counts_need_one_valid_type_per_row(sampler):
    rows = [{"suggested_type": "E-FP", "manual_type": "E-ANN"}, {"suggested_type": "E-BND", "manual_type": " E-BND "}]
    counts, changed = sampler.manual_counts(rows, "x.csv")
    assert counts == {"E-ANN": 1, "E-BND": 1} and changed == 1
    with pytest.raises(ValueError, match="line\\(s\\) 3"):
        sampler.manual_counts([rows[0], {"suggested_type": "E-FP", "manual_type": ""}], "x.csv")
    with pytest.raises(ValueError):
        sampler.manual_counts([{"suggested_type": "E-FP", "manual_type": "FP"}], "x.csv")


def test_manual_table_has_every_type_and_a_total(sampler):
    from collections import Counter

    rows = sampler.manual_table({"ml": Counter({"E-BND": 2, "E-ANN": 1}), "dl": Counter({"E-FP": 3})})
    assert [r["type"] for r in rows] == [*sampler.MANUAL_TYPES, "total"]
    assert rows[-1] == {"type": "total", "ML sample": "3", "DL sample": "3"}


def test_a_labelled_sample_is_detected(sampler, tmp_path):
    path = tmp_path / "s.csv"
    assert not sampler.has_labels(path)
    path.write_text("id,manual_type\na,\n", encoding="utf-8")
    assert not sampler.has_labels(path)
    path.write_text("id,manual_type\na,\nb,E-BND\n", encoding="utf-8")
    assert sampler.has_labels(path)
