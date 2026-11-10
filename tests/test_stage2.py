"""Stage-2 features and models, the end-to-end ML pipeline and the table writer."""
import csv
import unicodedata
from pathlib import Path

import pytest

from src.eval.tables import write_table
from src.features.tfidf import span_inputs
from src.models import linear

CHECKPOINTS = Path(__file__).resolve().parents[1] / "checkpoints"


def test_span_inputs_nfc_and_aspect():
    text = unicodedata.normalize("NFD", "Pin khỏe, giá cao")
    s = text.index(unicodedata.normalize("NFD", "giá"))
    out = span_inputs(text, [[0, s - 2, "BATTERY#POSITIVE"], [s, len(text), "PRICE"]])
    assert out == [("BATTERY", "Pin khỏe"), ("PRICE", "giá cao")]


def test_lr_and_majority_on_toy_data(tmp_path):
    X = [("BATTERY", "pin trâu"), ("BATTERY", "pin yếu"), ("CAMERA", "chụp đẹp"), ("CAMERA", "chụp mờ")] * 5
    y = ["POSITIVE", "NEGATIVE", "POSITIVE", "NEGATIVE"] * 5
    model = linear.make_lr(C=10).fit(X, y)
    assert list(model.predict([("BATTERY", "pin trâu lắm"), ("CAMERA", "ảnh mờ")])) == ["POSITIVE", "NEGATIVE"]
    linear.save(model, tmp_path / "lr.joblib")
    assert list(linear.load(tmp_path / "lr.joblib").predict([("CAMERA", "chụp đẹp")])) == ["POSITIVE"]
    majority = linear.make_majority().fit(X, ["POSITIVE"] * 15 + ["NEGATIVE"] * 5)
    assert set(majority.predict(X)) == {"POSITIVE"}


def test_write_table(tmp_path):
    write_table([{"setting": "Exact & 50%", "micro F1": 0.5906, "gold": 3}], tmp_path / "t", "SER&ACC #1")
    rows = list(csv.DictReader(open(tmp_path / "t.csv")))
    assert rows == [{"setting": "Exact & 50%", "micro F1": "59.06", "gold": "3"}]  # as in the .tex
    tex = (tmp_path / "t.tex").read_text()
    assert r"Exact \& 50\% & 59.06 & 3 \\" in tex
    assert r"\caption{SER\&ACC \#1}" in tex and r"\label{tab:t}" in tex


@pytest.mark.skipif(
    not ((CHECKPOINTS / "crf.crfsuite").exists() and (CHECKPOINTS / "lr.joblib").exists()),
    reason="train the CRF and LR first (scripts 04 and 05)",
)
def test_predict_ml_end_to_end():
    from src.pipeline.predict import predict, predict_polarity

    text = "Pin trâu, camera chụp đẹp nhưng giá hơi cao."
    out = predict(text)
    assert out and all(0 <= s < e <= len(text) and "#" in label for s, e, label in out)
    assert [s for s, *_ in out] == sorted(s for s, *_ in out)
    # oracle mode keeps the given spans and aspects, only adds a polarity
    oracle = predict_polarity([text], [[(0, 8, "BATTERY")]])[0]
    assert len(oracle) == 1 and oracle[0][:2] == [0, 8] and oracle[0][2].startswith("BATTERY#")
    assert predict("") == []
    # a caller that owns the models (the web demo) gets the same output
    from src.pipeline.predict import read_ml
    assert predict(text, models=read_ml()) == out


def test_predict_rejects_models_of_the_wrong_kind():
    from src.pipeline.predict import predict, predict_spans

    with pytest.raises(TypeError):
        predict_spans(["Pin trâu."], models=("crf", "lr"))  # checked before any checkpoint is read
    with pytest.raises(TypeError):
        predict("Pin trâu.", system="dl", models=("tagger", "classifier"))
