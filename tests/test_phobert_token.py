"""PhoBERT stage 1: token <-> word <-> subword alignment, decoding, and a tiny end-to-end training run."""
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")  # deliberately not in requirements.txt

from src.data.to_bio import TAGS, bio_to_spans  # noqa: E402
from src.data.tokenize import Token  # noqa: E402
from src.data.validate import load_jsonl  # noqa: E402
from src.models.phobert_token import (  # noqa: E402
    IGNORE_INDEX,
    LABEL2ID,
    PhoBERTTagger,
    encode_cached,
    encode_words,
    fit,
    save_checkpoint,
    tags_to_word_tags,
    training_example,
    word_tags_to_tags,
)
from src.utils import seed_run_problems  # noqa: E402

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


class FakeTokenizer:
    """Splits a word into subwords on "+"; a word starting with "!" has no subwords."""
    cls_token_id, sep_token_id, unk_token_id, pad_token_id = 0, 2, 3, 1

    def tokenize(self, word):
        return [] if word.startswith("!") else word.split("+")

    def convert_tokens_to_ids(self, tokens):
        return [10 + len(t) for t in tokens]


def test_encode_marks_first_subwords():
    enc = encode_words(FakeTokenizer(), ["a", "bb+c", "d"], 256)
    assert enc.input_ids == [0, 11, 12, 11, 11, 2]
    assert enc.word_positions == [1, 2, 4]
    assert not enc.truncated


def test_encode_word_without_subwords_becomes_unk():
    assert encode_words(FakeTokenizer(), ["!x"], 256).input_ids == [0, 3, 2]


def test_encode_drops_whole_words_at_max_length():
    # max_length 5 leaves 3 subwords: "a" fits, "b+c+d" does not, and "e" must not jump over it.
    enc = encode_words(FakeTokenizer(), ["a", "b+c+d", "e"], 5)
    assert enc.input_ids == [0, 11, 2]
    assert enc.word_positions == [1]
    assert enc.truncated


def test_encode_exact_fit_is_not_truncated():
    enc = encode_words(FakeTokenizer(), ["a", "b+c"], 5)
    assert len(enc.input_ids) == 5 and not enc.truncated


def test_encode_cached_reuses_the_encoding():
    tokenizer = FakeTokenizer()
    assert encode_cached(tokenizer, ("a", "b+c"), 256) is encode_cached(tokenizer, ("a", "b+c"), 256)
    assert encode_cached(tokenizer, ("a", "b+c"), 256) == encode_words(tokenizer, ["a", "b+c"], 256)


class _SavesText:
    def __init__(self, text):
        self.text = text

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "weights").write_text(self.text)


def _saved(text):
    return SimpleNamespace(model=_SavesText(text), tokenizer=_SavesText(text))


def test_save_checkpoint_replaces_the_previous_one(tmp_path):
    out = tmp_path / "ckpt"
    save_checkpoint(_saved("first"), out)
    save_checkpoint(_saved("second"), out)
    assert (out / "weights").read_text() == "second"
    assert not list(tmp_path.glob(".*.tmp"))


def test_failed_swap_keeps_the_previous_checkpoint(tmp_path, monkeypatch):
    out = tmp_path / "ckpt"
    save_checkpoint(_saved("best so far"), out)
    real_replace, calls = os.replace, []

    def fail_second_rename(src, dst):
        calls.append(dst)
        if len(calls) == 2:  # moving the old one aside worked; installing the new one fails
            raise OSError("disk full")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_second_rename)
    with pytest.raises(OSError, match="disk full"):
        save_checkpoint(_saved("new"), out)
    monkeypatch.undo()
    assert (out / "weights").read_text() == "best so far"
    assert not list(tmp_path.glob(".*.tmp"))


def test_checkpoint_retries_transient_windows_lock(tmp_path, monkeypatch):
    from src import utils

    out = tmp_path / "ckpt"
    save_checkpoint(_saved("previous"), out)
    real_replace, calls = os.replace, []

    def locked_once(src, dst):
        calls.append(dst)
        if len(calls) == 2:
            raise PermissionError("transient Windows lock")
        real_replace(src, dst)

    monkeypatch.setattr(utils, "_WINDOWS", True)
    monkeypatch.setattr(os, "replace", locked_once)
    monkeypatch.setattr(utils.time, "sleep", lambda _: None)
    save_checkpoint(_saved("new"), out)
    assert (out / "weights").read_text() == "new"
    assert len(calls) == 3
    assert not list(tmp_path.glob(".*.tmp"))


def test_failed_restore_leaves_the_previous_checkpoint_on_disk(tmp_path, monkeypatch):
    out = tmp_path / "ckpt"
    save_checkpoint(_saved("best so far"), out)
    real_replace, calls = os.replace, []

    def fail_after_moving_aside(src, dst):
        calls.append(dst)
        if len(calls) >= 2:
            raise OSError("disk failing")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_after_moving_aside)
    with pytest.raises(OSError):
        save_checkpoint(_saved("new"), out)
    monkeypatch.undo()
    kept = list(tmp_path.glob(".*.old.tmp"))
    assert len(kept) == 1 and (kept[0] / "weights").read_text() == "best so far"


def _run(seed=42, commit="abc", **config):
    return {"commit": commit, "config": {"seed": seed, "checkpoint": f"ckpt{seed}", "limit": None, "gpu": "RTX 3080",
                                         "batch_size": 16, **config}}


def test_comparable_seed_runs_pass():
    assert seed_run_problems([_run(42), _run(1234), _run(2026)]) == []


@pytest.mark.parametrize("other, expected", [
    (_run(1234, batch_size=8), "batch_size"),
    (_run(1234, gpu="RTX 3090"), "gpu"),
    (_run(1234, limit=200), "--limit"),
    (_run(1234, gpu=None), "GPU"),
    (_run(1234, commit="def"), "clean commit"),
    (_run(1234, commit="abc-dirty"), "clean commit"),
])
def test_seed_runs_that_cannot_be_averaged_are_refused(other, expected):
    assert any(expected in p for p in seed_run_problems([_run(42), other]))


def test_the_frozen_models_of_each_seed_differ_by_design():
    runs = [_run(s, frozen={"stage1": {"sha256": f"h{s}"}}) for s in (42, 1234, 2026)]
    assert seed_run_problems(runs) == []


def test_mixed_commits_can_be_allowed_but_settings_cannot():
    assert seed_run_problems([_run(42), _run(1234, commit="def")], allow_mixed_commits=True) == []
    assert seed_run_problems([_run(42), _run(1234, commit="def", batch_size=8)], allow_mixed_commits=True) != []


def test_one_seed_has_no_std():
    assert any("at least 2" in p for p in seed_run_problems([_run(42)]))


def test_word_tag_is_first_syllable_tag():
    tags = ["O", "B-BATTERY", "I-BATTERY", "I-BATTERY"]
    assert tags_to_word_tags(tags, [[0], [1, 2], [3]]) == ["O", "B-BATTERY", "I-BATTERY"]


def test_decode_word_tags():
    # B on the first syllable and I on the rest; a following I word continues the span.
    assert word_tags_to_tags(["B-PRICE", "I-PRICE", "O"], [[0, 1], [2, 3], [4]], 5) == [
        "B-PRICE", "I-PRICE", "I-PRICE", "I-PRICE", "O"]


def test_decode_repairs_bio():
    assert word_tags_to_tags(["O", "I-SCREEN"], [[0], [1, 2]], 3) == ["O", "B-SCREEN", "I-SCREEN"]
    assert word_tags_to_tags(["B-SCREEN", "I-PRICE"], [[0], [1]], 2) == ["B-SCREEN", "B-PRICE"]


def test_decode_truncated_words_stay_outside():
    assert word_tags_to_tags(["B-PRICE"], [[0], [1]], 2) == ["B-PRICE", "O"]


def test_training_labels_only_on_first_subwords():
    record = {"word_text": ["pin", "tr+âu"], "tags": ["O", "B-BATTERY", "I-BATTERY"], "words": [[0], [1, 2]]}
    features, truncated = training_example(FakeTokenizer(), record, 256)
    assert features["labels"] == [IGNORE_INDEX, LABEL2ID["O"], LABEL2ID["B-BATTERY"], IGNORE_INDEX, IGNORE_INDEX]
    assert features["attention_mask"] == [1] * 5
    assert not truncated


@pytest.mark.skipif(not (PROCESSED / "train.jsonl").exists(), reason="data/processed not built")
@pytest.mark.parametrize("split", ["train", "dev", "test"])
def test_gold_word_round_trip(split):
    """token tags -> word tags -> token tags loses nothing on gold-mode words, so labels are consistent."""
    for rec in load_jsonl(PROCESSED / f"{split}.jsonl"):
        back = word_tags_to_tags(tags_to_word_tags(rec["tags"], rec["words"]), rec["words"], len(rec["tokens"]))
        assert back == rec["tags"], rec["id"]
        tokens = [Token(*t) for t in rec["tokens"]]
        assert bio_to_spans(tokens, back) == bio_to_spans(tokens, rec["tags"]), rec["id"]


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained("vinai/phobert-base", local_files_only=True)
    except OSError:
        pytest.skip("PhoBERT tokenizer not cached")


def _tiny_tagger(tokenizer):
    from transformers import AutoModelForTokenClassification, RobertaConfig

    from src.models.phobert_token import ID2LABEL

    config = RobertaConfig(vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                           intermediate_size=64, num_labels=len(TAGS), id2label=ID2LABEL, label2id=LABEL2ID,
                           pad_token_id=tokenizer.pad_token_id)
    return PhoBERTTagger(AutoModelForTokenClassification.from_config(config), tokenizer, batch_size=2)


def test_fit_keeps_the_best_epoch_and_it_reloads(tokenizer, tmp_path):
    from src.utils import set_seed

    set_seed(42)
    record = {"word_text": ["pin", "trâu", "quá"], "words": [[0], [1], [2]], "tags": ["B-BATTERY", "I-BATTERY", "O"]}
    train = [record] * 8
    config = {"epochs": 3, "lr": 1e-3, "weight_decay": 0.0, "warmup_ratio": 0.1, "max_grad_norm": 1.0,
              "gradient_accumulation_steps": 2}
    f1s = iter([0.2, 0.7, 0.5])

    snapshots = {}

    def evaluate(tagger):
        f1 = next(f1s)
        snapshots[f1] = tagger.predict_words([record["word_text"]])
        return {"exact": {"micro": {"f1": f1}, "macro_f1": f1}, "partial": {"micro": {"f1": f1}, "macro_f1": f1}}

    out = tmp_path / "ckpt"
    result = fit(_tiny_tagger(tokenizer), train, config, 42, out, evaluate)

    assert result["best_epoch"] == 2 and result["best_exact_micro_f1"] == 0.7
    assert [h["epoch"] for h in result["history"]] == [1, 2, 3]
    assert result["train_truncated"] == 0
    reloaded = PhoBERTTagger.load(out)
    assert reloaded.predict_words([record["word_text"]]) == snapshots[0.7]
    assert not list(tmp_path.glob(".*.tmp"))  # no temp directories left behind


def test_predict_records_uses_inference_words(tokenizer):
    rec = {
        "word_text": ["GOLD"], "words": [[0]], "tokens": [["x", 0, 1]],
        "infer": {"word_text": ["pin", "trâu"], "words": [[0], [1]], "tokens": [["pin", 0, 3], ["trâu", 4, 8]]},
    }
    tags = _tiny_tagger(tokenizer).predict_records([rec], "infer")
    assert len(tags) == 1 and len(tags[0]) == 2
    assert all(t in TAGS for t in tags[0])


def test_predict_decodes_with_the_models_own_labels(tokenizer):
    tagger = _tiny_tagger(tokenizer)
    tagger.model.config.id2label = {i: "B-PRICE" for i in range(len(TAGS))}
    assert tagger.predict_words([["pin", "trâu"]]) == [["B-PRICE", "B-PRICE"]]


def test_predict_keeps_input_order_across_lengths(tokenizer):
    tagger = _tiny_tagger(tokenizer)
    docs = [["pin"] * 5, ["pin"], ["pin"] * 3]
    assert [len(t) for t in tagger.predict_words(docs)] == [5, 1, 3]
