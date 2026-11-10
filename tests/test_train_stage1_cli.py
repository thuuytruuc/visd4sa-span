"""scripts/04_train_stage1.py for PhoBERT: which files a run writes, what it refuses, and the E1 summary.

Runs the real script code with a tiny random model, so no GPU or PhoBERT weights are needed.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")  # deliberately not in requirements.txt

from src import utils  # noqa: E402
from src.data.to_bio import TAGS  # noqa: E402
from src.models import phobert_token  # noqa: E402
from src.models.phobert_token import ID2LABEL, LABEL2ID  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def stage1():
    spec = importlib.util.spec_from_file_location("train_stage1", ROOT / "scripts" / "04_train_stage1.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def base_model(tmp_path_factory):
    """A tiny PhoBERT-shaped model and the real tokenizer, saved where `from_pretrained` can read them offline."""
    from transformers import AutoModelForTokenClassification, AutoTokenizer, RobertaConfig

    try:
        tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base", local_files_only=True)
    except OSError:
        pytest.skip("PhoBERT tokenizer not cached")
    path = tmp_path_factory.mktemp("base")
    config = RobertaConfig(vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                           intermediate_size=64, num_labels=len(TAGS), id2label=ID2LABEL, label2id=LABEL2ID,
                           pad_token_id=tokenizer.pad_token_id)
    AutoModelForTokenClassification.from_config(config).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return str(path)


def _record(i: int) -> dict:
    tokens = [["pin", 0, 3], ["trâu", 4, 8], ["quá", 9, 12]]
    words, word_text = [[0], [1], [2]], ["pin", "trâu", "quá"]
    return {"id": str(i), "text": "pin trâu quá", "tokens": tokens, "nfc": ["pin", "trâu", "quá"],
            "tags": ["B-BATTERY", "I-BATTERY", "O"], "spans": [[0, 8, "BATTERY#POSITIVE"]],
            "words": words, "word_text": word_text,
            "infer": {"tokens": tokens, "nfc": ["pin", "trâu", "quá"], "words": words, "word_text": word_text}}


@pytest.fixture
def env(stage1, base_model, tmp_path, monkeypatch):
    """The script pointed at a temporary project; returns its directories and a clean commit."""
    processed, results, checkpoints = tmp_path / "processed", tmp_path / "results", tmp_path / "checkpoints"
    processed.mkdir()
    results.mkdir()
    for split in ("train", "dev"):
        lines = [json.dumps(_record(i), ensure_ascii=False) for i in range(4)]
        (processed / f"{split}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (results / "e1_crf_dev.json").write_bytes((ROOT / "reports" / "results" / "e1_crf_dev.json").read_bytes())
    for name, value in (("PROCESSED", processed), ("RESULTS_DIR", results), ("CHECKPOINTS", checkpoints),
                        ("TABLES", tmp_path / "tables"), ("ROOT", tmp_path), ("git_commit", lambda: "abc")):
        monkeypatch.setattr(stage1, name, value)
    monkeypatch.setattr(utils, "RESULTS_DIR", results)
    return argparse.Namespace(results=results, checkpoints=checkpoints, tables=tmp_path / "tables", config={
        "model_name": base_model, "seeds": [42, 1234], "lr": 1e-3, "epochs": 2, "batch_size": 16,
        "gradient_accumulation_steps": 1, "max_length": 64, "warmup_ratio": 0.1, "fp16": False,
        "weight_decay": 0.0, "max_grad_norm": 1.0,
    })


def _args(**overrides) -> argparse.Namespace:
    values = {"seed": 42, "limit": None, "epochs": None, "batch_size": None, "accumulation": None, "name": None,
              "allow_dirty": False, "require_cuda": False}
    return argparse.Namespace(**{**values, **overrides})


def _weights(path: Path) -> bytes:
    return (path / "model.safetensors").read_bytes()


def test_real_run_writes_a_finished_pair_with_the_starting_commit(stage1, env, monkeypatch):
    commits = iter(["start"])  # a second call would raise: the commit must be read exactly once, up front
    monkeypatch.setattr(stage1, "git_commit", lambda: next(commits))
    stage1.run_phobert(env.config, _args())
    assert (env.checkpoints / "phobert_token_seed42" / "model.safetensors").exists()
    assert not (env.checkpoints / "phobert_token_seed42.in_progress").exists()
    record = json.loads((env.results / "e1_phobert_dev_42.json").read_text(encoding="utf-8"))
    assert record["commit"] == "start"
    assert "selected_on_grid_edge" not in record["config"]  # would differ between comparable seeds
    assert record["metrics"]["checkpoint_sha256"] == utils.dir_sha256(env.checkpoints / "phobert_token_seed42")


def test_crash_keeps_the_previous_checkpoint_and_results(stage1, env, monkeypatch):
    stage1.run_phobert(env.config, _args())
    checkpoint, results = env.checkpoints / "phobert_token_seed42", env.results / "e1_phobert_dev_42.json"
    before = _weights(checkpoint), results.read_bytes()
    real_fit = phobert_token.fit

    def crash_after_training(tagger, train, config, seed, out_dir, evaluate):
        real_fit(tagger, train, config, seed, out_dir, evaluate)
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(phobert_token, "fit", crash_after_training)
    with pytest.raises(RuntimeError):
        stage1.run_phobert({**env.config, "lr": 5e-3}, _args())
    assert (_weights(checkpoint), results.read_bytes()) == before


def test_named_runs_leave_the_real_checkpoint_alone_and_keep_the_seed(stage1, env):
    for seed in (42, 1234):
        stage1.run_phobert(env.config, _args(seed=seed, name="side_experiment"))
    stage1.run_phobert(env.config, _args(name="side_experiment", epochs=1))
    assert {p.name for p in env.checkpoints.iterdir()} == {
        "side_experiment_seed42", "side_experiment_seed1234", "side_experiment_seed42_debug"}
    assert {p.name for p in env.results.glob("side_experiment_*.json")} == {
        "side_experiment_42.json", "side_experiment_1234.json", "side_experiment_42_debug.json"}


@pytest.mark.parametrize("flags", [{"epochs": 1}, {"limit": 2}])
def test_debug_runs_never_use_the_real_names(stage1, env, flags):
    stage1.run_phobert(env.config, _args(**flags))
    assert (env.checkpoints / "phobert_token_seed42_debug").is_dir()
    assert (env.results / "e1_phobert_dev_42_debug.json").exists()
    assert not (env.checkpoints / "phobert_token_seed42").exists()
    assert not (env.results / "e1_phobert_dev_42.json").exists()


def test_real_run_refuses_a_dirty_tree_before_training(stage1, env, monkeypatch):
    monkeypatch.setattr(stage1, "git_commit", lambda: "abc-dirty")
    monkeypatch.setattr(phobert_token, "fit", lambda *a: pytest.fail("trained on a dirty tree"))
    with pytest.raises(SystemExit, match="uncommitted"):
        stage1.run_phobert(env.config, _args())


def test_debug_run_may_use_a_dirty_tree(stage1, env, monkeypatch):
    monkeypatch.setattr(stage1, "git_commit", lambda: "abc-dirty")
    stage1.run_phobert(env.config, _args(limit=2))
    assert (env.results / "e1_phobert_dev_42_debug.json").exists()


def test_explicit_dirty_run_archives_actual_source(stage1, env, monkeypatch):
    monkeypatch.setattr(stage1, "git_commit", lambda: "abc-dirty")
    (stage1.ROOT / "requirements.txt").write_text("example==1.0\n", encoding="utf-8")
    stage1.run_phobert(env.config, _args(allow_dirty=True))
    record = json.loads((env.results / "e1_phobert_dev_42.json").read_text(encoding="utf-8"))
    digest = record["config"]["source_sha256"]
    snapshot = stage1.ROOT / "logs" / "source_snapshots" / digest
    assert record["commit"] == "abc-dirty"
    assert (snapshot / "requirements.txt").read_text(encoding="utf-8") == "example==1.0\n"
    assert (snapshot / "manifest.json").exists()


def test_effective_batch_must_match_the_spec(stage1, env, monkeypatch):
    monkeypatch.setattr(phobert_token, "fit", lambda *a: pytest.fail("trained with the wrong effective batch"))
    with pytest.raises(SystemExit, match="effective batch is 8"):
        stage1.run_phobert(env.config, _args(batch_size=8))


def test_batch_8_with_accumulation_2_is_allowed(stage1, env):
    stage1.run_phobert(env.config, _args(batch_size=8, accumulation=2))
    assert (env.results / "e1_phobert_dev_42.json").exists()


def test_best_epoch_on_the_last_epoch_is_flagged(stage1, env, monkeypatch):
    real_fit = phobert_token.fit

    def best_is_last(*args):
        return {**real_fit(*args), "best_epoch": 3}

    monkeypatch.setattr(phobert_token, "fit", best_is_last)
    stage1.run_phobert({**env.config, "epochs": 3}, _args())
    record = json.loads((env.results / "e1_phobert_dev_42.json").read_text(encoding="utf-8"))
    assert record["metrics"]["selected_on_grid_edge"] == ["epoch"]


def _train_two_seeds(stage1, env) -> None:
    for seed in env.config["seeds"]:
        stage1.run_phobert(env.config, _args(seed=seed))
        path = env.results / f"e1_phobert_dev_{seed}.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        record["config"]["gpu"] = "RTX 3080"  # these ran on CPU; --summarize only accepts GPU runs
        path.write_text(json.dumps(record), encoding="utf-8")


def test_summarize_writes_the_e1_tables(stage1, env):
    _train_two_seeds(stage1, env)
    stage1.summarize_phobert(env.config)
    table = (env.tables / "dev_e1_stage1.csv").read_text(encoding="utf-8")
    assert "PhoBERT (2 seeds)" in table and " ± " in table and "Paper (test)" in table
    assert (env.tables / "dev_e1_aspects.tex").exists()
    assert (env.results / "e1_phobert_dev.json").exists()


def test_summarize_refuses_seeds_that_differ(stage1, env):
    _train_two_seeds(stage1, env)
    path = env.results / "e1_phobert_dev_1234.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["config"]["batch_size"] = 8
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SystemExit, match="batch_size differs"):
        stage1.summarize_phobert(env.config)
    assert not env.tables.exists()


@pytest.mark.parametrize("argv", [
    ["--model", "crf", "--summarize"],
    ["--model", "crf", "--epochs", "1"],
    ["--model", "phobert", "--allow-mixed-commits"],
    ["--model", "phobert", "--summarize", "--epochs", "3"],
    ["--model", "phobert", "--summarize", "--limit", "5"],
    ["--model", "phobert", "--summarize", "--name", "x"],
    ["--model", "crf", "--require-cuda"],
    ["--model", "phobert", "--summarize", "--allow-dirty"],
])
def test_flags_that_would_be_ignored_are_rejected(stage1, monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["04_train_stage1.py", "--config", "unused.yaml", *argv])
    monkeypatch.setattr(stage1, "run_crf", lambda *a: pytest.fail("started CRF training"))
    monkeypatch.setattr(stage1, "run_phobert", lambda *a: pytest.fail("started PhoBERT training"))
    with pytest.raises(SystemExit) as err:
        stage1.main()
    assert err.value.code == 2  # argparse's usage error
