from pathlib import Path

import pytest

from src.data.to_bio import TAGS, bio_to_spans, repair_bio, snap_boundaries, spans_to_bio
from src.data.tokenize import tokenize
from src.data.validate import load_jsonl, validate_split

ROOT = Path(__file__).resolve().parents[1]
SYLLABLES = frozenset({"nhận", "định", "chung", "pin", "tình", "trâu"})


def test_tag_set_has_21_tags():
    assert len(TAGS) == 21 and TAGS[0] == "O"


def test_spans_to_bio_and_back():
    text = "kiểu dáng thì đẹp,cầm chắc tay,nhưng loa nhỏ quá"
    spans = [[0, 30, "DESIGN#POSITIVE"], [37, 48, "FEATURES#NEGATIVE"]]
    tokens = tokenize(text, cut_points=[0, 30, 37, 48])
    tags = spans_to_bio(tokens, spans)
    assert tags[:2] == ["B-DESIGN", "I-DESIGN"] and tags[tokens.index(next(t for t in tokens if t.text == "loa"))] == "B-FEATURES"
    assert bio_to_spans(tokens, tags) == [(0, 30, "DESIGN"), (37, 48, "FEATURES")]


def test_adjacent_spans_of_same_aspect_stay_separate():
    text = "máy quá OKPin trâu"
    spans = [[0, 10, "GENERAL#POSITIVE"], [10, 18, "GENERAL#POSITIVE"]]
    tokens = tokenize(text, cut_points=[0, 10, 18])
    assert bio_to_spans(tokens, spans_to_bio(tokens, spans)) == [(0, 10, "GENERAL"), (10, 18, "GENERAL")]


def test_repair_turns_stray_inside_tags_into_new_spans():
    assert repair_bio(["O", "I-PRICE", "I-PRICE", "I-CAMERA", "B-PRICE"]) == ["O", "B-PRICE", "I-PRICE", "B-CAMERA", "B-PRICE"]


def test_snap_extends_a_cut_syllable():
    text = "Hoàn thiện. Nhận định chung"
    spans, counts = snap_boundaries(text, [[13, 27, "GENERAL#POSITIVE"]], SYLLABLES)
    assert spans == [[12, 27, "GENERAL#POSITIVE"]] and counts["snapped"] == 1


def test_snap_keeps_glued_word_boundaries():
    text = "máy quá OKPin trâu"
    spans, counts = snap_boundaries(text, [[10, 18, "BATTERY#POSITIVE"]], SYLLABLES)
    assert spans == [[10, 18, "BATTERY#POSITIVE"]] and counts["kept_glued"] == 1


def test_snap_ignores_runs_that_are_not_one_syllable():
    # "độcòn" is two glued words: a 2-char fragment must not be pulled into the span.
    text = "nóng 50 độcòn lại ok"
    spans, counts = snap_boundaries(text, [[0, 10, "PERFORMANCE#NEGATIVE"]], SYLLABLES)
    assert spans == [[0, 10, "PERFORMANCE#NEGATIVE"]] and counts["kept_other"] == 1


def test_snap_never_overlaps_the_neighbour():
    text = "Nhận định"
    spans, _ = snap_boundaries(text, [[0, 1, "GENERAL#NEUTRAL"], [1, 9, "GENERAL#NEUTRAL"]],
                               frozenset({"nhận", "định"}))
    assert spans[1][0] == 1


def test_validate_sorts_clips_and_trims():
    raw = [{"text": "pin trâu ", "labels": [[4, 12, "BATTERY#POSITIVE"], [0, 4, "BATTERY#POSITIVE"]]}]
    cleaned, counts, _ = validate_split(raw, "t")
    assert cleaned[0]["labels"] == [[0, 3, "BATTERY#POSITIVE"], [4, 8, "BATTERY#POSITIVE"]]
    assert counts["oob_clipped"] == 1 and counts["unsorted_records"] == 1 and counts["whitespace_trimmed"] == 2


@pytest.mark.skipif(not (ROOT / "data/raw/train.jsonl").exists(), reason="run scripts/00_download_data.sh")
@pytest.mark.skipif(not (ROOT / "vncorenlp").exists(), reason="run scripts/setup_vncorenlp.py")
@pytest.mark.parametrize("split", ["train", "dev", "test"])
def test_roundtrip_on_full_split(split):
    from src.data.segment import load_syllables

    syllables = load_syllables()
    cleaned, _, _ = validate_split(load_jsonl(ROOT / f"data/raw/{split}.jsonl"), split)
    bad = []
    for rec in cleaned:
        spans, _ = snap_boundaries(rec["text"], rec["labels"], syllables)
        tokens = tokenize(rec["text"], cut_points=[p for s, e, _ in spans for p in (s, e)])
        gold = [(s, e, lab.split("#")[0]) for s, e, lab in spans]
        if bio_to_spans(tokens, spans_to_bio(tokens, spans)) != gold:
            bad.append(rec["id"])
    assert not bad, bad[:10]


def test_mid_word_spans_by_form_reads_offsets_against_each_form():
    from src.data.validate import mid_word_spans_by_form
    import unicodedata

    text = unicodedata.normalize("NFD", "khỏe pin")  # offsets made on this decomposed text
    end = text.index(" ")
    records = [{"text": text, "labels": [[0, end, "GENERAL#POSITIVE"], [end + 1, len(text), "BATTERY#POSITIVE"]]}]
    counts = mid_word_spans_by_form(records)
    assert counts["raw"] == 0 and counts["NFD"] == 0
    assert counts["NFC"] == 1  # NFC shortens "khỏe": the second span's start lands inside "pin"
    assert records[0]["text"] == text  # the records are not changed


def test_duplicate_texts_counts_repeats_and_cross_split_overlap():
    from src.data.validate import duplicate_texts

    splits = {"train": [{"text": "a"}, {"text": "a"}, {"text": "a"}, {"text": "b"}],
              "dev": [{"text": "b"}, {"text": "c"}], "test": [{"text": "a"}, {"text": "d"}]}
    assert duplicate_texts(splits) == {"within": {"train": 2, "dev": 0, "test": 0},
                                       "shared": {"train/dev": 1, "train/test": 1, "dev/test": 0}}
