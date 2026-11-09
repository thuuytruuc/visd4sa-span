"""CRF features (R1) and the CRF wrapper on a toy corpus."""
import copy
import pickle
import threading
import time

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
    with pytest.raises(ValueError, match="Invalid model file"):  # pycrfsuite's error, not some unrelated one
        CRFTagger.load(path)  # at load time, not on the first predict()


def _toy_tagger(tmp_path) -> tuple[CRFTagger, list[list[dict]]]:
    X, y = [], []
    for text in ["pin trâu lắm", "camera đẹp quá"] * 10:
        tokens = tokenize(text)
        X.append(sent_features([t.text for t in tokens], [(t.start, t.end) for t in tokens]))
        y.append(["B-X", "I-X", "O"])
    path = tmp_path / "toy.crfsuite"
    CRFTagger(c1=0.0, c2=0.01, max_iter=20, model_path=path).fit(X, y)
    return CRFTagger.load(path), X


def test_crf_predict_is_thread_safe(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    tagger, X = _toy_tagger(tmp_path)
    expected = tagger.predict(X)
    real, state = tagger.crf.tagger_, {"active": 0, "overlaps": 0, "calls": 0}
    guard = threading.Lock()

    class SlowTagger:  # widens the race window, so calls that overlap are caught every time
        def tag(self, xseq):
            with guard:
                state["active"] += 1
                state["calls"] += 1
                state["overlaps"] += state["active"] > 1
            time.sleep(0.001)
            try:
                return real.tag(xseq)
            finally:
                with guard:
                    state["active"] -= 1

    tagger.crf._tagger = SlowTagger()  # what sklearn-crfsuite's predict() calls, once per sequence
    with ThreadPoolExecutor(8) as pool:
        outputs = list(pool.map(lambda _: tagger.predict(X), range(16)))
    assert state["calls"] == 16 * len(X)  # the stand-in really was used (a library change could bypass it)
    assert state["overlaps"] == 0  # never two pycrfsuite calls at once
    assert all(out == expected for out in outputs)


def test_crf_tagger_pickles(tmp_path):
    tagger, X = _toy_tagger(tmp_path)
    copy = pickle.loads(pickle.dumps(tagger))  # a process pool or copy.deepcopy does this
    assert copy.predict(X) == tagger.predict(X)


def test_crf_copies_share_the_lock_only_with_the_tagger(tmp_path):
    tagger, X = _toy_tagger(tmp_path)
    shallow, deep = copy.copy(tagger), copy.deepcopy(tagger)
    assert shallow.crf is tagger.crf and shallow._lock is tagger._lock  # same pycrfsuite Tagger, same lock
    assert deep.crf is not tagger.crf and deep._lock is not tagger._lock
    assert deep.predict(X) == shallow.predict(X) == tagger.predict(X)
