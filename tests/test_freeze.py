"""The test-split freeze (spec §6): configs/final/checkpoints.yaml and 06_evaluate's check against it."""
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from src.utils import file_sha256

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "configs" / "final" / "checkpoints.yaml"
RESULTS = ROOT / "reports" / "results"


@pytest.fixture(scope="module")
def evaluation():
    spec = importlib.util.spec_from_file_location("evaluate", ROOT / "scripts" / "06_evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def ml_project(evaluation, tmp_path, monkeypatch):
    """Three ML model files and a checkpoints.yaml freezing them, in tmp_path."""
    (tmp_path / "checkpoints").mkdir()
    ml = {}
    for name in ("crf", "lr", "majority"):
        path = tmp_path / "checkpoints" / f"{name}.bin"
        path.write_bytes(name.encode())
        ml[name] = {"path": f"checkpoints/{name}.bin", "sha256": file_sha256(path)}
    frozen = tmp_path / "checkpoints.yaml"
    frozen.write_text(yaml.safe_dump({"ml": ml, "dl": {}}), encoding="utf-8")
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    monkeypatch.setattr(evaluation, "FROZEN", frozen)
    return tmp_path


def test_frozen_ml_models_pass_and_are_returned(evaluation, ml_project):
    assert set(evaluation.frozen_checkpoints("ml", None)) == {"crf", "lr", "majority"}


def test_a_changed_ml_model_is_refused(evaluation, ml_project):
    (ml_project / "checkpoints" / "lr.bin").write_bytes(b"retrained")
    with pytest.raises(SystemExit, match="lr.bin is not the frozen model"):
        evaluation.frozen_checkpoints("ml", None)


def test_a_missing_ml_model_is_refused(evaluation, ml_project):
    (ml_project / "checkpoints" / "crf.bin").unlink()
    with pytest.raises(SystemExit, match="crf.bin is missing"):
        evaluation.frozen_checkpoints("ml", None)


def test_an_unfrozen_seed_is_refused(evaluation, ml_project):
    with pytest.raises(SystemExit, match="seed 7 is not frozen"):
        evaluation.frozen_checkpoints("dl", 7)


@pytest.mark.skipif(not FROZEN.exists(), reason="configs not frozen yet")
def test_the_frozen_phobert_models_are_the_dev_evaluated_ones():
    """Each frozen SYS-DL checkpoint is the one its dev E7 evaluation verified."""
    frozen = yaml.safe_load(FROZEN.read_text(encoding="utf-8"))["dl"]
    for seed, stages in frozen.items():
        evaluated = json.loads((RESULTS / f"eval_dl_dev_{seed}.json").read_text(encoding="utf-8"))["config"]["checkpoint"]
        for stage, entry in stages.items():
            assert (entry["path"], entry["sha256"]) == (evaluated[stage]["path"], evaluated[stage]["sha256"]), (seed, stage)


@pytest.mark.skipif(not FROZEN.exists(), reason="configs not frozen yet")
def test_the_frozen_configs_hold_the_selected_hyperparameters():
    crf = yaml.safe_load((ROOT / "configs" / "final" / "crf.yaml").read_text(encoding="utf-8"))
    lr = yaml.safe_load((ROOT / "configs" / "final" / "lr.yaml").read_text(encoding="utf-8"))
    e1 = json.loads((RESULTS / "e1_crf_dev.json").read_text(encoding="utf-8"))["config"]
    e2 = json.loads((RESULTS / "e2_lr_dev.json").read_text(encoding="utf-8"))["config"]
    assert (crf["c1"], crf["c2"], crf["max_iter"]) == (e1["selected"]["c1"], e1["selected"]["c2"], e1["max_iter"])
    assert {"C": lr["C"], "class_weight": lr["class_weight"]} == e2["selected"]
