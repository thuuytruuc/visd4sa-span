"""PhoBERT stage 2 and SYS-DL: span input, training, the pipeline and the scripts, with tiny random models."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")  # deliberately not in requirements.txt

from src import utils  # noqa: E402
from src.data.to_bio import TAGS  # noqa: E402
from src.data.validate import ASPECTS, POLARITIES, load_jsonl  # noqa: E402
from src.models import phobert_seq, phobert_token  # noqa: E402
from src.models.phobert_seq import (  # noqa: E402
    ASPECT_WORDS,
    ID2LABEL,
    LABEL2ID,
    PolarityClassifier,
    encode_pair,
    fit,
    pair_inputs,
    span_text,
)
from src.models.phobert_token import PhoBERTTagger  # noqa: E402
from src.pipeline.predict import DLModels, predict_batch, predict_polarity, predict_spans  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
TEXT = "pin trâu quá"


def _source() -> dict:
    return {"tokens": [["kiểu", 0, 4], ["dáng", 5, 9], ["đẹp", 10, 13]], "nfc": ["kiểu", "dáng", "đẹp"],
            "words": [[0, 1], [2]], "word_text": ["kiểu_dáng", "đẹp"]}


def test_every_aspect_has_vietnamese_words():
    assert set(ASPECT_WORDS) == set(ASPECTS)


def test_span_text_uses_segmented_words():
    assert span_text(_source(), 0, 13) == "kiểu_dáng đẹp"
    assert span_text(_source(), 10, 13) == "đẹp"


def test_span_text_keeps_only_the_syllables_inside_a_cut_word():
    assert span_text(_source(), 5, 13) == "dáng đẹp"


def test_pair_inputs_ignores_polarity():
    assert pair_inputs(_source(), [[0, 9, "DESIGN#POSITIVE"], [10, 13, "SER&ACC"]]) == [
        ("thiết_kế", "kiểu_dáng"), ("dịch_vụ phụ_kiện", "đẹp")]


@pytest.mark.skipif(not (PROCESSED / "train.jsonl").exists(), reason="data/processed not built")
@pytest.mark.parametrize("split", ["train", "dev"])
def test_every_gold_span_covers_whole_gold_words(split):
    for rec in load_jsonl(PROCESSED / f"{split}.jsonl"):
        for start, end, _ in rec["spans"]:
            assert span_text(rec, start, end), rec["id"]
            for word in rec["words"]:
                inside = [rec["tokens"][i][1] < end and rec["tokens"][i][2] > start for i in word]
                assert all(inside) or not any(inside), rec["id"]


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained("vinai/phobert-base", local_files_only=True)
    except OSError:
        pytest.skip("PhoBERT tokenizer not cached")


def test_encode_pair_is_a_text_pair(tokenizer):
    ids, truncated = encode_pair(tokenizer, "pin", "trâu quá", 256)
    assert tokenizer.convert_ids_to_tokens(ids) == ["<s>", "pin", "</s>", "</s>", "trâu", "quá", "</s>"]
    assert not truncated


def test_encode_pair_cuts_only_the_span(tokenizer):
    ids, truncated = encode_pair(tokenizer, "pin", " ".join(["trâu"] * 50), 10)
    tokens = tokenizer.convert_ids_to_tokens(ids)
    assert truncated and len(ids) == 10 and tokens[:4] == ["<s>", "pin", "</s>", "</s>"] and tokens[-1] == "</s>"


def _tiny_config(tokenizer, id2label: dict, label2id: dict):
    from transformers import RobertaConfig

    return RobertaConfig(vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=64, num_labels=len(id2label), id2label=id2label, label2id=label2id,
                         pad_token_id=tokenizer.pad_token_id)


def _tiny_classifier(tokenizer) -> PolarityClassifier:
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_config(_tiny_config(tokenizer, ID2LABEL, LABEL2ID))
    return PolarityClassifier(model, tokenizer, batch_size=2)


def _tiny_tagger(tokenizer) -> PhoBERTTagger:
    from transformers import AutoModelForTokenClassification

    model = AutoModelForTokenClassification.from_config(
        _tiny_config(tokenizer, phobert_token.ID2LABEL, phobert_token.LABEL2ID))
    return PhoBERTTagger(model, tokenizer, batch_size=2)


def test_predict_returns_labels_in_input_order(tokenizer):
    classifier = _tiny_classifier(tokenizer)
    classifier.model.config.id2label = {i: f"class{i}" for i in range(3)}
    pairs = [("pin", " ".join(["trâu"] * 9)), ("pin", "trâu"), ("giá", "rẻ quá")]
    out = classifier.predict(pairs)
    assert len(out) == 3 and all(label.startswith("class") for label in out)
    assert [classifier.predict([pair])[0] for pair in pairs] == out


def test_fit_keeps_the_best_macro_f1_and_it_reloads(tokenizer, tmp_path):
    from src.utils import set_seed

    set_seed(42)
    pairs, labels = [("pin", "trâu quá")] * 4 + [("giá", "đắt quá")] * 4, ["POSITIVE"] * 4 + ["NEGATIVE"] * 4
    config = {"epochs": 3, "lr": 1e-3, "weight_decay": 0.0, "warmup_ratio": 0.1, "max_grad_norm": 1.0,
              "gradient_accumulation_steps": 1}
    scores, snapshots = iter([0.2, 0.7, 0.5]), {}

    def evaluate(classifier):
        f1 = next(scores)
        snapshots[f1] = classifier.predict(pairs)
        return {"accuracy": f1, "macro_f1": f1, "per_class": {"NEUTRAL": {"recall": 0.0, "f1": 0.0}}}

    out = tmp_path / "ckpt"
    result = fit(_tiny_classifier(tokenizer), pairs, labels, config, 42, out, evaluate)
    assert result["best_epoch"] == 2 and result["best_macro_f1"] == 0.7
    assert [h["macro_f1"] for h in result["history"]] == [0.2, 0.7, 0.5]
    assert result["train_spans"] == 8 and result["train_truncated"] == 0
    assert PolarityClassifier.load(out).predict(pairs) == snapshots[0.7]


def _record(i: int) -> dict:
    tokens = [["pin", 0, 3], ["trâu", 4, 8], ["quá", 9, 12]]
    nfc, words, word_text = ["pin", "trâu", "quá"], [[0], [1], [2]], ["pin", "trâu", "quá"]
    return {"id": str(i), "text": TEXT, "tokens": tokens, "nfc": nfc, "tags": ["B-BATTERY", "I-BATTERY", "O"],
            "spans": [[0, 8, "BATTERY#POSITIVE"]], "words": words, "word_text": word_text,
            "infer": {"tokens": tokens, "nfc": nfc, "words": words, "word_text": word_text}}


def test_pipeline_uses_the_given_segmentation_and_formats_triples(tokenizer):
    models = DLModels(_tiny_tagger(tokenizer), _tiny_classifier(tokenizer))
    infer = [_record(0)["infer"]]
    spans = predict_spans([TEXT], "dl", models, infer)
    assert len(spans) == 1 and all(s[2] in ASPECTS for s in spans[0])
    oracle = predict_polarity([TEXT], [[(0, 8, "BATTERY")]], "dl", models, infer)[0]
    assert len(oracle) == 1 and oracle[0][:2] == [0, 8]
    aspect, polarity = oracle[0][2].split("#")
    assert aspect == "BATTERY" and polarity in POLARITIES
    assert isinstance(predict_batch([TEXT], "dl", models, infer)[0], list)


def test_pipeline_does_not_call_the_segmenter_when_given_one(tokenizer, monkeypatch):
    import src.pipeline.predict as predict_module

    monkeypatch.setattr(predict_module, "segment_text", lambda text: pytest.fail("ran VnCoreNLP"))
    predict_batch([TEXT], "dl", DLModels(_tiny_tagger(tokenizer), _tiny_classifier(tokenizer)), [_record(0)["infer"]])


def test_segmentation_count_must_match(tokenizer):
    models = DLModels(_tiny_tagger(tokenizer), _tiny_classifier(tokenizer))
    with pytest.raises(ValueError, match="2 comments but 1"):
        predict_spans([TEXT, TEXT], "dl", models, [_record(0)["infer"]])


def test_ml_rejects_a_segmentation():
    with pytest.raises(ValueError, match="only SYS-DL"):
        predict_spans([TEXT], "ml", segmented=[{}])


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name.replace(".py", "").replace("0", "s"), ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def stage2():
    return _script("05_train_stage2.py")


@pytest.fixture(scope="module")
def evaluation():
    return _script("06_evaluate.py")


@pytest.fixture(scope="module")
def base_model(tokenizer, tmp_path_factory):
    from transformers import AutoModelForSequenceClassification

    path = tmp_path_factory.mktemp("base")
    AutoModelForSequenceClassification.from_config(_tiny_config(tokenizer, ID2LABEL, LABEL2ID)).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return str(path)


@pytest.fixture
def project(tmp_path, monkeypatch):
    processed, results = tmp_path / "processed", tmp_path / "results"
    processed.mkdir()
    results.mkdir()
    for split in ("train", "dev"):
        lines = [json.dumps(_record(i), ensure_ascii=False) for i in range(4)]
        (processed / f"{split}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(utils, "RESULTS_DIR", results)
    return argparse.Namespace(processed=processed, results=results, checkpoints=tmp_path / "checkpoints",
                              tables=tmp_path / "tables", figures=tmp_path / "figures", root=tmp_path)


@pytest.fixture
def stage2_env(stage2, base_model, project, monkeypatch):
    for name, value in (("PROCESSED", project.processed), ("RESULTS_DIR", project.results), ("CHECKPOINTS", project.checkpoints),
                        ("TABLES", project.tables), ("ROOT", project.root), ("git_commit", lambda: "abc")):
        monkeypatch.setattr(stage2, name, value)
    for model in ("majority", "lr"):
        (project.results / f"e2_{model}_dev.json").write_bytes((ROOT / "reports" / "results" / f"e2_{model}_dev.json").read_bytes())
    project.config = {"model_name": base_model, "seeds": [42, 1234], "lr": 1e-3, "epochs": 2, "batch_size": 16,
                      "gradient_accumulation_steps": 1, "max_length": 64, "warmup_ratio": 0.1, "fp16": False,
                      "weight_decay": 0.0, "max_grad_norm": 1.0}
    return project


def _args(**overrides) -> argparse.Namespace:
    values = {"seed": 42, "limit": None, "epochs": None, "batch_size": None, "accumulation": None, "name": None, "require_cuda": False}
    return argparse.Namespace(**{**values, **overrides})


def test_real_run_writes_a_finished_pair_with_the_starting_commit(stage2, stage2_env, monkeypatch):
    commits = iter(["start"])  # a second call would raise: the commit must be read exactly once, up front
    monkeypatch.setattr(stage2, "git_commit", lambda: next(commits))
    stage2.run_phobert(stage2_env.config, _args())
    assert (stage2_env.checkpoints / "phobert_seq_seed42" / "model.safetensors").exists()
    assert not (stage2_env.checkpoints / "phobert_seq_seed42.in_progress").exists()
    record = json.loads((stage2_env.results / "e2_phobert_dev_42.json").read_text(encoding="utf-8"))
    assert record["commit"] == "start" and record["metrics"]["train_spans"] == 4


def test_debug_runs_never_use_the_real_names(stage2, stage2_env):
    stage2.run_phobert(stage2_env.config, _args(epochs=1))
    assert (stage2_env.checkpoints / "phobert_seq_seed42_debug").is_dir()
    assert not (stage2_env.checkpoints / "phobert_seq_seed42").exists()


def test_real_run_refuses_a_dirty_tree_and_the_wrong_batch(stage2, stage2_env, monkeypatch):
    monkeypatch.setattr(phobert_seq, "fit", lambda *a: pytest.fail("trained anyway"))
    with pytest.raises(SystemExit, match="effective batch is 8"):
        stage2.run_phobert(stage2_env.config, _args(batch_size=8))
    monkeypatch.setattr(stage2, "git_commit", lambda: "abc-dirty")
    with pytest.raises(SystemExit, match="uncommitted"):
        stage2.run_phobert(stage2_env.config, _args())


def test_crash_keeps_the_previous_checkpoint_and_results(stage2, stage2_env, monkeypatch):
    stage2.run_phobert(stage2_env.config, _args())
    checkpoint, results = stage2_env.checkpoints / "phobert_seq_seed42", stage2_env.results / "e2_phobert_dev_42.json"
    before = (checkpoint / "model.safetensors").read_bytes(), results.read_bytes()
    monkeypatch.setattr(phobert_seq, "fit", lambda *a: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")))
    with pytest.raises(RuntimeError):
        stage2.run_phobert(stage2_env.config, _args())
    assert ((checkpoint / "model.safetensors").read_bytes(), results.read_bytes()) == before


def _train_two_seeds(stage2, env) -> None:
    for seed in env.config["seeds"]:
        stage2.run_phobert(env.config, _args(seed=seed))
        path = env.results / f"e2_phobert_dev_{seed}.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        record["config"]["gpu"] = "RTX 5060 Ti"  # these ran on CPU; --summarize only accepts GPU runs
        path.write_text(json.dumps(record), encoding="utf-8")


def test_summarize_writes_the_e2_table(stage2, stage2_env):
    _train_two_seeds(stage2, stage2_env)
    stage2.summarize_phobert(stage2_env.config)
    table = (stage2_env.tables / "dev_e2_stage2.csv").read_text(encoding="utf-8")
    assert "Majority" in table and "TF-IDF + LR" in table and "PhoBERT (2 seeds)" in table and " ± " in table


def test_summarize_refuses_seeds_that_differ(stage2, stage2_env):
    _train_two_seeds(stage2, stage2_env)
    path = stage2_env.results / "e2_phobert_dev_1234.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["config"]["epochs"] = 3
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SystemExit, match="epochs differs"):
        stage2.summarize_phobert(stage2_env.config)


@pytest.mark.parametrize("argv", [
    ["--model", "lr", "--summarize"],
    ["--model", "majority", "--epochs", "1"],
    ["--model", "lr", "--name", "x"],
    ["--model", "phobert", "--allow-mixed-commits"],
    ["--model", "phobert", "--summarize", "--epochs", "3"],
    ["--model", "phobert", "--summarize", "--require-cuda"],
])
def test_stage2_flags_that_would_be_ignored_are_rejected(stage2, monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["05_train_stage2.py", "--config", "unused.yaml", *argv])
    monkeypatch.setattr(stage2, "run_phobert", lambda *a: pytest.fail("started training"))
    with pytest.raises(SystemExit) as err:
        stage2.main()
    assert err.value.code == 2


@pytest.fixture
def eval_env(evaluation, project, tokenizer, monkeypatch):
    for name, value in (("PROCESSED", project.processed), ("RESULTS_DIR", project.results), ("CHECKPOINTS", project.checkpoints),
                        ("TABLES", project.tables), ("FIGURES", project.figures), ("ROOT", project.root)):
        monkeypatch.setattr(evaluation, name, value)
    monkeypatch.setattr(utils, "git_commit", lambda: "abc")
    monkeypatch.setattr(evaluation, "read_dl", lambda seed: DLModels(_tiny_tagger(tokenizer), _tiny_classifier(tokenizer)))
    return project


def _evaluate(evaluation, monkeypatch, *argv) -> None:
    monkeypatch.setattr(sys, "argv", ["06_evaluate.py", "--system", "dl", *argv])
    evaluation.main()


def test_dl_evaluation_writes_per_seed_results_and_no_tables(evaluation, eval_env, monkeypatch):
    _evaluate(evaluation, monkeypatch, "--seed", "42")
    record = json.loads((eval_env.results / "eval_dl_dev_42.json").read_text(encoding="utf-8"))
    assert record["config"]["seed"] == 42 and "seconds" not in record["config"]
    assert {"triple_oracle", "triple_pipeline", "stage1"} <= set(record["metrics"])
    assert (eval_env.checkpoints / "predictions" / "dl_dev_42.jsonl").exists()
    assert (eval_env.figures / "dev_dl_seed42_confusion_aspect.pdf").exists()
    assert not eval_env.tables.exists()


def test_dl_summary_writes_the_e7_table(evaluation, eval_env, monkeypatch):
    for seed in ("42", "1234", "2026"):
        _evaluate(evaluation, monkeypatch, "--seed", seed)
    _evaluate(evaluation, monkeypatch, "--summarize")
    table = (eval_env.tables / "dev_dl_e7_triple.csv").read_text(encoding="utf-8")
    assert "Oracle, exact" in table and "Pipeline, partial" in table and " ± " in table and "Paper, exact (test)" in table


def test_dl_summary_needs_every_seed(evaluation, eval_env, monkeypatch):
    with pytest.raises(SystemExit, match="evaluate seed 42 first"):
        _evaluate(evaluation, monkeypatch, "--summarize")


@pytest.mark.parametrize("argv", [
    ["--system", "dl"],
    ["--system", "ml", "--seed", "42"],
    ["--system", "ml", "--summarize"],
    ["--system", "dl", "--summarize", "--seed", "42"],
    ["--system", "dl", "--seed", "42", "--allow-mixed-commits"],
    ["--system", "dl", "--seed", "42", "--split", "test"],
])
def test_evaluate_rejects_bad_flag_combinations(evaluation, monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["06_evaluate.py", *argv])
    with pytest.raises(SystemExit) as err:
        evaluation.main()
    assert err.value.code == 2
