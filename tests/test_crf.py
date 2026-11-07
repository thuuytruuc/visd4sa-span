"""CRF features (R1) and the CRF wrapper on a toy corpus."""
import pytest

from src.data.to_bio import bio_to_spans, spans_to_bio
from src.data.tokenize import tokenize
from src.features.crf_features import sent_features, shape
from src.models.crf import CRFTagger


def test_shape():
    assert shape("Pin") == "Xx"
    assert shape("iPhone12") == "xXxd"
    assert shape("...") == "."
    assert shape("khỏe") == "x"


def test_sent_features_window_and_markers():
    tokens = tokenize("máy quá OKPin trâu")  # glued: OK|Pin
    f = sent_features([t.text for t in tokens], [(t.start, t.end) for t in tokens])
    assert [t.text for t in tokens] == ["máy", "quá", "OK", "Pin", "trâu"]
    assert f[0]["BOS"] and "EOS" not in f[0] and "-1:low" not in f[0]
    assert f[0]["+2:low"] == "ok" and f[4]["EOS"]
    assert f[3]["glued"] is True and f[2]["glued"] is False
    assert f[3]["-1:bigram"] == "ok|pin" and f[3]["low"] == "pin"
    assert f[2]["is_upper"] and f[3]["is_title"]
    assert f[3]["pre2"] == "pi" and f[3]["suf3"] == "pin"


def test_crf_learns_toy_task(tmp_path):
    texts = ["pin trâu lắm", "camera đẹp quá", "pin yếu", "camera mờ lắm"] * 10
    spans = {"pin": "BATTERY", "camera": "CAMERA"}
    X, y = [], []
    for text in texts:
        words = text.split()
        gold = [[0, len(" ".join(words[:2])), spans[words[0]]]]  # "pin trâu", "camera đẹp", ...
        tokens = tokenize(text, cut_points=[p for s, e, _ in gold for p in (s, e)])
        X.append(sent_features([t.text for t in tokens], [(t.start, t.end) for t in tokens]))
        y.append(spans_to_bio(tokens, gold))
    path = tmp_path / "toy.crfsuite"
    CRFTagger(c1=0.0, c2=0.01, max_iter=50, model_path=path).fit(X, y)
    tagger = CRFTagger.load(path)
    tokens = tokenize("camera đẹp lắm")
    tags = tagger.predict([sent_features([t.text for t in tokens], [(t.start, t.end) for t in tokens])])[0]
    assert bio_to_spans(tokens, tags) == [(0, 10, "CAMERA")]


def test_crf_load_fails_on_a_corrupt_file(tmp_path):
    path = tmp_path / "corrupt.crfsuite"
    path.write_bytes(b"not a crfsuite model")
    with pytest.raises(Exception):
        CRFTagger.load(path)  # at load time, not on the first predict()
