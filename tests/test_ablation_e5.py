"""scripts/08_ablation_e5.py: the units each E5 variant tags, their decoding, and the script's guard."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src.data.normalize import normalize_tokens
from src.data.to_bio import spans_to_bio
from src.data.tokenize import Token, tokenize
from src.data.validate import load_jsonl
from src.models.crf import featurize

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


@pytest.fixture(scope="module")
def e5():
    spec = importlib.util.spec_from_file_location("ablation_e5", ROOT / "scripts" / "08_ablation_e5.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _source(text: str, cuts=(), words=None) -> dict:
    tokens = tokenize(text, cuts)
    words = words or [[i] for i in range(len(tokens))]
    return {"tokens": [list(t) for t in tokens], "nfc": normalize_tokens(tokens), "words": words,
            "word_text": ["_".join(normalize_tokens(tokens)[i] for i in w) for w in words]}


def _record(text: str, spans: list, gold_words=None, infer_words=None) -> dict:
    """A data/processed record built like 02/03 do (words given by hand instead of VnCoreNLP)."""
    gold = _source(text, [p for s, e, _ in spans for p in (s, e)], gold_words)
    tags = spans_to_bio([Token(*t) for t in gold["tokens"]], spans)
    return {"id": "x", "text": text, **gold, "tags": tags, "spans": spans, "infer": _source(text, (), infer_words)}


GLUED = _record("máy tốtPin trâu", [[7, 15, "BATTERY#POSITIVE"]])  # the span starts inside the glued run


def test_full_view_is_the_e1_crf_input(e5):
    for mode in ("gold", "infer"):
        assert e5.features(e5.view(GLUED, "full", mode)) == featurize([GLUED], mode)[0]


def test_without_the_glued_split_the_run_stays_one_token(e5):
    full, ablated = e5.view(GLUED, "full", "infer"), e5.view(GLUED, "no_glued_split", "infer")
    assert [t.text for t in full.tokens] == ["máy", "tốt", "Pin", "trâu"]
    assert [t.text for t in ablated.tokens] == ["máy", "tốtPin", "trâu"]
    assert (e5.unreachable(GLUED, full), e5.unreachable(GLUED, ablated)) == (0, 1)
    # In training the gold cut still splits it, so the labels stay exact
    assert [t.text for t in e5.view(GLUED, "no_glued_split", "gold").tokens] == ["máy", "tốt", "Pin", "trâu"]


def test_no_nfc_reads_the_raw_token_text(e5):
    decomposed = "pin tốt"  # "tốt" as o + combining circumflex + combining acute: NFC composes it
    rec = _record(decomposed, [[0, 3, "BATTERY#POSITIVE"]])
    assert e5.view(rec, "no_nfc", "gold").units == ["pin", "tốt"]
    assert e5.view(rec, "full", "gold").units == ["pin", "tốt"]


def test_words_tag_the_first_syllable_and_decode_back_to_syllables(e5):
    rec = _record("kiểu dáng đẹp quá", [[0, 13, "DESIGN#POSITIVE"]], gold_words=[[0, 1], [2], [3]],
                  infer_words=[[0, 1], [2], [3]])
    v = e5.view(rec, "words", "gold")
    assert v.units == ["kiểu_dáng", "đẹp", "quá"] and v.offsets() == [(0, 9), (10, 13), (14, 17)]
    assert e5.unit_tags(rec, "words", v) == ["B-DESIGN", "I-DESIGN", "O"]
    assert e5.decode(v, ["B-DESIGN", "I-DESIGN", "O"]) == [(0, 13, "DESIGN")]


def test_a_word_crossing_a_gold_boundary_cannot_be_predicted_exactly(e5):
    rec = _record("pin trâu quá", [[0, 3, "BATTERY#POSITIVE"]], infer_words=[[0, 1], [2]])  # "pin_trâu"
    assert e5.unreachable(rec, e5.view(rec, "words", "infer")) == 1


@pytest.mark.skipif(not (PROCESSED / "dev.jsonl").exists(), reason="data/processed not built")
@pytest.mark.parametrize("variant", ["full", "no_glued_split", "words", "no_nfc"])
def test_gold_labels_round_trip_on_dev(e5, variant):
    """Training labels lose nothing: decoding a variant's gold unit tags gives the gold spans back."""
    for rec in load_jsonl(PROCESSED / "dev.jsonl"):
        v = e5.view(rec, variant, "gold")
        assert e5.decode(v, e5.unit_tags(rec, variant, v)) == [(s, e, label.split("#")[0]) for s, e, label in rec["spans"]], rec["id"]


def _scores(f1: float) -> dict:
    side = {"micro": {"precision": f1, "recall": f1, "f1": f1}, "macro_f1": f1}
    return {"exact": side, "partial": side}


def test_table_shows_the_change_against_the_full_pipeline(e5):
    results = {v: {"scores": _scores(f1), "dev_unreachable_boundaries": n}
               for v, f1, n in (("full", 0.59, 3), ("words", 0.5712, 40))}
    rows = e5.table_rows(results)
    assert [r["change"] for r in rows] == ["", "-1.88"]
    assert rows[1]["unreachable boundaries"] == "40"


def test_nothing_is_written_unless_the_full_variant_reproduces_e1(e5, tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "crf.yaml").write_text("max_iter: 5\n", encoding="utf-8")
    e1 = {"config": {"selected": {"c1": 0.1, "c2": 0.5}},
          "metrics": {"dev": {"infer": {"exact": {"micro": {"f1": 0.5906}}}}}}
    (tmp_path / "e1_crf_dev.json").write_text(json.dumps(e1), encoding="utf-8")
    for name, value in (("ROOT", tmp_path), ("RESULTS_DIR", tmp_path), ("TABLES", tmp_path / "tables")):
        monkeypatch.setattr(e5, name, value)
    monkeypatch.setattr(e5, "run_variant", lambda variant, *a: {
        "variant": variant, "scores": _scores(0.5 if variant == "full" else 0.4),
        "dev_unreachable_boundaries": 0, "dev_gold_boundaries": 2, "seconds": 0})
    monkeypatch.setattr(sys, "argv", ["08_ablation_e5.py", "--jobs", "1"])
    with pytest.raises(SystemExit, match="does not reproduce E1"):
        e5.main()
    assert not (tmp_path / "tables").exists() and not (tmp_path / "e5_crf_dev.json").exists()
