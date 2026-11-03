"""P1 normalization and P4 segmentation alignment (no JVM needed except the last test)."""
import json
import unicodedata
from collections import Counter
from pathlib import Path

import pytest

from src.data import segment
from src.data.normalize import normalize_tokens
from src.data.segment import align_words, chunk_starts, segment_tokens, vncorenlp_available, word_texts

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


def test_normalize_tokens_keeps_offsets():
    decomposed = unicodedata.normalize("NFD", "khỏe")
    tokens = [[decomposed, 0, len(decomposed)], ["pin", 6, 9]]
    assert normalize_tokens(tokens) == ["khỏe", "pin"]
    assert tokens[0][2] == len(decomposed)  # offsets untouched


def test_align_plain_words():
    assert align_words(["kiểu", "dáng", "đẹp", ","], ["kiểu_dáng", "đẹp", ","]) == ([0, 0, 1, 2], ["kiểu", "dáng", "đẹp", ","], 0)


def test_align_tolerates_tone_respelling_and_emoji_corruption():
    word_of, forms, _ = align_words(["mở", "khóa", "😍"], ["mở", "khoá", ""])
    assert word_of == [0, 1, 2]
    assert forms == ["mở", "khoá", "😍"]  # keep VnCoreNLP's tone placement, never the corrupted emoji


def test_align_split_token_and_literal_underscore():
    word_of, forms, split = align_words(["¹123", "a", "_", "b"], ["¹", "123_a", "_", "b"])
    assert word_of == [0, 1, 2, 3] and split == 1


def test_align_mismatch():
    assert align_words(["pin", "trâu"], ["pin"]) is None
    assert align_words(["pin"], ["pin", "trâu"]) is None
    assert align_words(["pin"], ["pịn"]) is None


def test_chunk_starts_break_after_span_end_followed_by_space():
    # "pin trâu máy đẹp": span [0, 8) ends before a space, so "máy" opens a chunk
    offsets = [(0, 3), (4, 8), (9, 12), (13, 16)]
    assert chunk_starts(offsets, [0, 8]) == [0, 2]
    assert chunk_starts(offsets, [4, 12]) == [0, 1, 3]


def test_segment_tokens_per_chunk_and_fallback(monkeypatch):
    calls = []

    def fake(text):
        calls.append(text)
        return ["BROKEN"] if "x" in text else text.replace("pin trâu", "pin_trâu").split()

    monkeypatch.setitem(segment.SEGMENTERS, "fake", fake)
    stats = Counter()
    tokens = ["pin", "trâu", "máy", "x"]
    words, forms = segment_tokens(tokens, [0, 2], "fake", stats)
    assert calls == ["pin trâu", "máy x"]
    assert words == [[0, 1], [2], [3]]
    assert word_texts(forms, words) == ["pin_trâu", "máy", "x"]
    assert stats["fallback_chunks"] == 1 and stats["chunks"] == 2
    # a chunk boundary between "pin" and "trâu" keeps them apart
    words, _ = segment_tokens(tokens[:2], [0, 1], "fake")
    assert words == [[0], [1]]


@pytest.mark.skipif(not (PROCESSED / "dev.jsonl").exists(), reason="run scripts/03_preprocess.py first")
def test_processed_dev_invariants():
    for line in open(PROCESSED / "dev.jsonl", encoding="utf-8"):
        rec = json.loads(line)
        tokens = rec["tokens"]
        assert [i for w in rec["words"] for i in w] == list(range(len(tokens)))
        cuts = {p for s, e, _ in rec["spans"] for p in (s, e)}
        for w in rec["words"]:
            for i in w[1:]:  # no word crosses a gold span boundary
                assert tokens[i][1] not in cuts and tokens[i - 1][2] not in cuts
        infer = rec["infer"]
        assert [i for w in infer["words"] for i in w] == list(range(len(infer["tokens"])))
        assert len(rec["word_text"]) == len(rec["words"])


@pytest.mark.skipif(not vncorenlp_available(), reason="VnCoreNLP not installed")
def test_vncorenlp_segments_compound_words():
    tokens = ["Kiểu", "dáng", "đẹp", ",", "nhân", "viên", "nhiệt", "tình"]
    words, forms = segment_tokens(tokens)
    assert word_texts(forms, words) == ["Kiểu_dáng", "đẹp", ",", "nhân_viên", "nhiệt_tình"]
