"""PhoBERT stage 2 and SYS-DL: span input, training, the pipeline and the scripts, with tiny random models."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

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
    values = {"seed": 42, "limit": None, "epochs": None, "batch_size": None, "accumulation": None, "name": None,
              "require_cuda": False, "allow_dirty": False}
    return argparse.Namespace(**{**values, **overrides})


def test_real_run_writes_a_finished_pair_with_the_starting_commit(stage2, stage2_env, monkeypatch):
    commits = iter(["start"])  # a second call would raise: the commit must be read exactly once, up front
    monkeypatch.setattr(stage2, "git_commit", lambda: next(commits))
    stage2.run_phobert(stage2_env.config, _args())
    checkpoint = stage2_env.checkpoints / "phobert_seq_seed42"
    assert (checkpoint / "model.safetensors").exists()
    assert not (stage2_env.checkpoints / "phobert_seq_seed42.in_progress").exists()
    record = json.loads((stage2_env.results / "e2_phobert_dev_42.json").read_text(encoding="utf-8"))
    assert record["commit"] == "start" and record["metrics"]["train_spans"] == 4
    assert record["metrics"]["checkpoint_sha256"] == utils.dir_sha256(checkpoint)


def test_debug_runs_never_use_the_real_names(stage2, stage2_env):
    stage2.run_phobert(stage2_env.config, _args(epochs=1))
    assert (stage2_env.checkpoints / "phobert_seq_seed42_debug").is_dir()
    assert not (stage2_env.checkpoints / "phobert_seq_seed42").exists()


def test_named_runs_keep_the_seed_and_the_debug_suffix(stage2, stage2_env):
    for seed in (42, 1234):
        stage2.run_phobert(stage2_env.config, _args(seed=seed, name="e2_try"))
    stage2.run_phobert(stage2_env.config, _args(name="e2_try", limit=2))
    assert {p.name for p in stage2_env.checkpoints.iterdir()} == {"e2_try_seed42", "e2_try_seed1234", "e2_try_seed42_debug"}
    assert {p.name for p in stage2_env.results.glob("e2_try_*.json")} == {
        "e2_try_42.json", "e2_try_1234.json", "e2_try_42_debug.json"}  # *_debug.json is gitignored


def test_explicit_dirty_run_archives_the_source(stage2, stage2_env, monkeypatch):
    monkeypatch.setattr(stage2, "git_commit", lambda: "abc-dirty")
    (stage2_env.root / "requirements.txt").write_text("example==1.0\n", encoding="utf-8")
    stage2.run_phobert(stage2_env.config, _args(allow_dirty=True))
    record = json.loads((stage2_env.results / "e2_phobert_dev_42.json").read_text(encoding="utf-8"))
    snapshot = stage2_env.root / "logs" / "source_snapshots" / record["config"]["source_sha256"]
    assert record["commit"] == "abc-dirty" and (snapshot / "manifest.json").exists()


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
    ["--model", "phobert", "--summarize", "--allow-dirty"],
    ["--model", "lr", "--allow-dirty"],
])
def test_stage2_flags_that_would_be_ignored_are_rejected(stage2, monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["05_train_stage2.py", "--config", "unused.yaml", *argv])
    monkeypatch.setattr(stage2, "run_phobert", lambda *a: pytest.fail("started training"))
    with pytest.raises(SystemExit) as err:
        stage2.main()
    assert err.value.code == 2


SEEDS = (42, 1234, 2026)


def _write_training_record(project, stage: str, seed: int, sha256: str | None, dev_score: float = 0.5) -> None:
    """What 04/05 save for a trained seed: its checkpoint hash (None for runs from before it was recorded)."""
    name, dev = {"stage1": ("e1_phobert_dev", {"infer": {"exact": {"micro": {"f1": dev_score}}}}),
                 "stage2": ("e2_phobert_dev", {"macro_f1": dev_score})}[stage]
    metrics = {"dev": dev, **({"checkpoint_sha256": sha256} if sha256 else {})}
    record = {"commit": "trained", "config": {"seed": seed, "device": "cpu", "fp16_used": False}, "metrics": metrics}
    (project.results / f"{name}_{seed}.json").write_text(json.dumps(record), encoding="utf-8")


@pytest.fixture
def eval_env(evaluation, project, tokenizer, monkeypatch):
    for name, value in (("PROCESSED", project.processed), ("RESULTS_DIR", project.results), ("CHECKPOINTS", project.checkpoints),
                        ("TABLES", project.tables), ("FIGURES", project.figures), ("ROOT", project.root)):
        monkeypatch.setattr(evaluation, name, value)
    monkeypatch.setattr(utils, "git_commit", lambda: "abc")
    (project.processed / "test.jsonl").write_text((project.processed / "dev.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    for seed in SEEDS:  # trained checkpoints, with the records their training runs wrote
        for stage, wrapper in (("stage1", _tiny_tagger(tokenizer)), ("stage2", _tiny_classifier(tokenizer))):
            path = project.checkpoints / evaluation.TRAINED[stage][0].format(seed)
            wrapper.model.save_pretrained(path)
            tokenizer.save_pretrained(path)
            _write_training_record(project, stage, seed, utils.dir_sha256(path))
    monkeypatch.setattr(evaluation, "read_dl", lambda seed: DLModels(
        PhoBERTTagger.load(project.checkpoints / f"phobert_token_seed{seed}", batch_size=2),
        PolarityClassifier.load(project.checkpoints / f"phobert_seq_seed{seed}", batch_size=2)))
    return project


def _evaluate(evaluation, monkeypatch, *argv) -> None:
    monkeypatch.setattr(sys, "argv", ["06_evaluate.py", "--system", "dl", *argv])
    evaluation.main()


def test_dl_evaluation_writes_per_seed_results_and_no_tables(evaluation, eval_env, monkeypatch):
    _evaluate(evaluation, monkeypatch, "--seed", "42")
    record = json.loads((eval_env.results / "eval_dl_dev_42.json").read_text(encoding="utf-8"))
    config = record["config"]
    assert config["seed"] == 42 and "seconds" not in config
    assert (config["device"], config["fp16"], config["gpu"]) == ("cpu", False, None)
    assert config["max_length"] == {"stage1": 256, "stage2": 256}
    assert config["checkpoint"]["stage2"]["sha256"] == utils.dir_sha256(eval_env.checkpoints / "phobert_seq_seed42")
    assert config["checkpoint"]["stage1"]["verified_by"] == "sha256"
    assert {"triple_oracle", "triple_pipeline", "stage1"} <= set(record["metrics"])
    assert (eval_env.checkpoints / "predictions" / "dl_dev_42.jsonl").exists()
    assert (eval_env.figures / "dev_dl_seed42_confusion_aspect.pdf").exists()
    assert not eval_env.tables.exists()


def _nothing_written(env, seed: int = 42) -> bool:
    return not any(env.results.glob(f"eval_dl_*_{seed}.json")) and not (env.checkpoints / "predictions").exists()


def test_dl_evaluation_refuses_a_checkpoint_that_is_not_the_trained_one(evaluation, eval_env, monkeypatch):
    _write_training_record(eval_env, "stage2", 42, "0" * 64)  # e.g. seed 42 was retrained, or the copy is stale
    with pytest.raises(SystemExit, match="phobert_seq_seed42 is not the checkpoint"):
        _evaluate(evaluation, monkeypatch, "--seed", "42")
    assert _nothing_written(eval_env)


def test_dl_evaluation_needs_the_training_record(evaluation, eval_env, monkeypatch):
    (eval_env.results / "e1_phobert_dev_42.json").unlink()
    with pytest.raises(SystemExit, match="train seed 42 first"):
        _evaluate(evaluation, monkeypatch, "--seed", "42")


def test_a_run_without_a_hash_must_reproduce_its_dev_score(evaluation, eval_env, monkeypatch):
    _evaluate(evaluation, monkeypatch, "--seed", "42")
    metrics = json.loads((eval_env.results / "eval_dl_dev_42.json").read_text(encoding="utf-8"))["metrics"]
    (eval_env.results / "eval_dl_dev_42.json").unlink()
    _write_training_record(eval_env, "stage1", 42, None, dev_score=0.123)  # not what this checkpoint scores
    _write_training_record(eval_env, "stage2", 42, None, dev_score=metrics["stage2_oracle"]["macro_f1"])
    with pytest.raises(SystemExit, match="does not reproduce its training dev score"):
        _evaluate(evaluation, monkeypatch, "--seed", "42")
    assert not (eval_env.results / "eval_dl_dev_42.json").exists()

    _write_training_record(eval_env, "stage1", 42, None, dev_score=metrics["stage1"]["exact"]["micro"]["f1"])
    _evaluate(evaluation, monkeypatch, "--seed", "42")
    record = json.loads((eval_env.results / "eval_dl_dev_42.json").read_text(encoding="utf-8"))
    assert record["config"]["checkpoint"]["stage1"]["verified_by"] == "dev score"


def test_test_split_without_a_hash_needs_the_dev_evaluation_first(evaluation, eval_env, monkeypatch):
    for stage in ("stage1", "stage2"):
        _write_training_record(eval_env, stage, 42, None)
    with pytest.raises(SystemExit, match="evaluate seed 42 on dev first"):
        _evaluate(evaluation, monkeypatch, "--seed", "42", "--split", "test", "--confirm-test")
    assert _nothing_written(eval_env)


def _freeze(evaluation, env, monkeypatch, stage2_sha256: str | None = None) -> None:
    """configs/final/checkpoints.yaml for seed 42 as the tests' checkpoints are, or with another stage-2 hash."""
    frozen = {"ml": {}, "dl": {42: {
        stage: {"path": f"checkpoints/{evaluation.TRAINED[stage][0].format(42)}",
                "sha256": utils.dir_sha256(env.checkpoints / evaluation.TRAINED[stage][0].format(42))}
        for stage in ("stage1", "stage2")}}}
    if stage2_sha256:
        frozen["dl"][42]["stage2"]["sha256"] = stage2_sha256
    path = env.root / "configs" / "final" / "checkpoints.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(frozen), encoding="utf-8")
    monkeypatch.setattr(evaluation, "FROZEN", path)


def test_test_split_needs_frozen_models(evaluation, eval_env, monkeypatch):
    monkeypatch.setattr(evaluation, "FROZEN", eval_env.root / "configs" / "final" / "checkpoints.yaml")
    with pytest.raises(SystemExit, match="freeze the configs"):
        _evaluate(evaluation, monkeypatch, "--seed", "42", "--split", "test", "--confirm-test")
    assert _nothing_written(eval_env)


def test_test_split_refuses_a_model_that_is_not_the_frozen_one(evaluation, eval_env, monkeypatch):
    _freeze(evaluation, eval_env, monkeypatch, stage2_sha256="0" * 64)  # e.g. seed 42 retrained after the freeze
    with pytest.raises(SystemExit, match="phobert_seq_seed42 is not the frozen model"):
        _evaluate(evaluation, monkeypatch, "--seed", "42", "--split", "test", "--confirm-test")
    assert _nothing_written(eval_env)


def test_test_split_records_the_frozen_models(evaluation, eval_env, monkeypatch):
    _freeze(evaluation, eval_env, monkeypatch)
    _evaluate(evaluation, monkeypatch, "--seed", "42", "--split", "test", "--confirm-test")
    config = json.loads((eval_env.results / "eval_dl_test_42.json").read_text(encoding="utf-8"))["config"]
    assert config["frozen"]["stage1"]["sha256"] == config["checkpoint"]["stage1"]["sha256"]


def test_dl_summary_writes_the_e7_table(evaluation, eval_env, monkeypatch):
    for seed in ("42", "1234", "2026"):
        _evaluate(evaluation, monkeypatch, "--seed", seed)
    _evaluate(evaluation, monkeypatch, "--summarize")
    table = (eval_env.tables / "dev_dl_e7_triple.csv").read_text(encoding="utf-8")
    assert "Oracle, exact" in table and "Pipeline, partial" in table and " ± " in table and "Paper, exact (test)" in table


def test_dl_summary_needs_every_seed(evaluation, eval_env, monkeypatch):
    with pytest.raises(SystemExit, match="evaluate seed 42 first"):
        _evaluate(evaluation, monkeypatch, "--summarize")


def test_dl_summary_refuses_seeds_evaluated_with_and_without_fp16(evaluation, eval_env, monkeypatch):
    for seed in SEEDS:
        _evaluate(evaluation, monkeypatch, "--seed", str(seed))
    path = eval_env.results / "eval_dl_dev_1234.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["config"].update(device="cuda", fp16=True, gpu="RTX 5060 Ti")
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SystemExit, match="fp16 differs"):
        _evaluate(evaluation, monkeypatch, "--summarize")


def test_dl_summary_needs_the_same_seeds_in_both_configs(evaluation, eval_env, tmp_path, monkeypatch):
    token_config = tmp_path / "phobert_token.yaml"
    token_config.write_text("seeds: [42, 1234, 7]\n", encoding="utf-8")
    monkeypatch.setattr(evaluation, "TOKEN_CONFIG", token_config)
    with pytest.raises(SystemExit, match="need the same seeds|needs the same seeds"):
        _evaluate(evaluation, monkeypatch, "--summarize")


def test_read_dl_names_a_missing_checkpoint(tmp_path, monkeypatch):
    import src.pipeline.predict as predict_module

    monkeypatch.setattr(predict_module, "CHECKPOINTS", tmp_path)
    with pytest.raises(FileNotFoundError, match="phobert_token_seed42"):
        predict_module.read_dl(42, "cpu")


def test_read_dl_uses_the_configs_inference_settings():
    import yaml

    from src.pipeline.predict import inference_settings

    config = yaml.safe_load((ROOT / "configs" / "phobert_seq.yaml").read_text(encoding="utf-8"))
    settings = inference_settings("phobert_seq.yaml", "cpu")
    assert settings == {"device": "cpu", "max_length": config["max_length"], "batch_size": config["batch_size"], "fp16": False}
    assert inference_settings("phobert_seq.yaml", "cuda")["fp16"] == bool(config["fp16"])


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
