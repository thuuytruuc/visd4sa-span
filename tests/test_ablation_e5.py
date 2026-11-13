"""scripts/08_ablation_e5.py: the units each E5 variant tags, their decoding, and the script's guard."""
import importlib.util
import json
import sys
import unicodedata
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
    raw = "to\u0302\u0301t"  # t, o, combining circumflex, combining acute, t
    composed = unicodedata.normalize("NFC", raw)
    assert raw != composed  # escapes, not literals: the two forms look the same on screen
    rec = _record(f"pin {raw}", [[0, 3, "BATTERY#POSITIVE"]])
    assert e5.view(rec, "no_nfc", "gold").units == ["pin", raw]
    assert e5.view(rec, "full", "gold").units == ["pin", composed]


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


@pytest.mark.skipif(not all((p.exists() for p in (PROCESSED / "dev.jsonl", ROOT / "reports" / "bio_conversion.json",
                                                   ROOT / "reports" / "preprocess.json"))),
                    reason="data/processed or its reports not built")
def test_unreachable_boundaries_match_the_preprocessing_reports(e5):
    """E5's views agree with the counts 02_to_bio and 03_preprocess recorded when they built the data."""
    bio = json.loads((ROOT / "reports" / "bio_conversion.json").read_text(encoding="utf-8"))["dev"]["counts"]
    words = json.loads((ROOT / "reports" / "preprocess.json").read_text(encoding="utf-8"))["dev"]["infer"]
    expected = {"full": bio["unreachable_boundaries"], "no_nfc": bio["unreachable_boundaries"],
                "no_glued_split": bio["unreachable_boundaries_no_glued_split"],
                "words": words["unreachable_boundaries_word_level"]}
    dev = load_jsonl(PROCESSED / "dev.jsonl")
    assert {variant: sum(e5.unreachable(rec, e5.view(rec, variant, "infer")) for rec in dev)
            for variant in expected} == expected


def _scores(f1: float) -> dict:
    side = {"micro": {"precision": f1, "recall": f1, "f1": f1}, "macro_f1": f1}
    return {"exact": side, "partial": side}


def test_table_shows_the_change_against_the_full_pipeline(e5):
    results = {v: {"scores": _scores(f1), "dev_unreachable_boundaries": n}
               for v, f1, n in (("full", 0.59, 3), ("words", 0.5712, 40))}
    rows = e5.table_rows(results)
    assert [r["change"] for r in rows] == ["", "-1.88"]
    assert rows[1]["unreachable boundaries"] == "40"


@pytest.fixture
def fake_run(e5, tmp_path, monkeypatch):
    """main() against a fake E1 (max_iter 7, F1 0.5906) in tmp_path, with run_variant recording its calls.

    Returns (run, calls): run(*args) runs main with those arguments; the full variant scores 0.5."""
    import src.utils

    e1 = {"config": {"selected": {"c1": 0.1, "c2": 0.5}, "max_iter": 7},
          "metrics": {"dev": {"infer": {"exact": {"micro": {"f1": 0.5906}}}}}}
    (tmp_path / "e1_crf_dev.json").write_text(json.dumps(e1), encoding="utf-8")
    for module in (e5, src.utils):  # save_run writes to src.utils.RESULTS_DIR: never the real results
        monkeypatch.setattr(module, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(e5, "ROOT", tmp_path)  # main prints the results path relative to ROOT
    monkeypatch.setattr(e5, "TABLES", tmp_path / "tables")
    monkeypatch.setattr(e5, "CHECKPOINTS", tmp_path / "checkpoints")
    calls = []

    def run_variant(variant, c1, c2, max_iter, limit, model_path):
        calls.append((variant, max_iter))
        return {"variant": variant, "scores": _scores(0.5 if variant == "full" else 0.4),
                "dev_unreachable_boundaries": 0, "dev_gold_boundaries": 2, "seconds": 0}

    monkeypatch.setattr(e5, "run_variant", run_variant)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["08_ablation_e5.py", "--jobs", "1", *args])
        e5.main()

    return run, calls


def test_nothing_is_written_unless_the_full_variant_reproduces_e1(fake_run, tmp_path):
    run, calls = fake_run
    with pytest.raises(SystemExit, match="does not reproduce E1"):
        run()
    assert {max_iter for _, max_iter in calls} == {7}  # E1's own max_iter, not configs/crf.yaml's
    assert not (tmp_path / "tables").exists() and not (tmp_path / "e5_crf_dev.json").exists()


def test_a_real_run_without_the_full_variant_stops_before_training(fake_run, tmp_path):
    run, calls = fake_run
    with pytest.raises(SystemExit, match="must include the full variant"):
        run("--variants", "words")
    assert calls == [] and not (tmp_path / "e5_crf_dev.json").exists()


def test_a_repeated_variant_is_trained_once(fake_run, tmp_path):
    run, calls = fake_run
    run("--variants", "words", "words", "--limit", "5")  # debug run: no E1 check, so it gets to save
    assert calls == [("words", 7)]
    saved = json.loads((tmp_path / "e5_crf_dev_debug.json").read_text(encoding="utf-8"))
    assert saved["config"]["variants"] == ["words"]
