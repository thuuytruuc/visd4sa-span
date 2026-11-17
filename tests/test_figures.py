"""scripts/09_figures.py: the per-aspect comparison with the paper's Table 4."""
import importlib.util
from pathlib import Path

import pytest

from src.data.validate import ASPECTS
from src.eval.tables import PAPER_ASPECT_F1

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "results"


@pytest.fixture(scope="module")
def figures():
    spec = importlib.util.spec_from_file_location("figures", ROOT / "scripts" / "09_figures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_paper_table_4_covers_every_aspect():
    assert set(PAPER_ASPECT_F1) == set(ASPECTS)
    assert (PAPER_ASPECT_F1["CAMERA"], PAPER_ASPECT_F1["STORAGE"], PAPER_ASPECT_F1["PRICE"]) == (0.7643, 0.4590, 0.4735)


def test_aspect_rows_show_the_seed_mean_and_sample_std(figures):
    rows = figures.aspect_rows({"PRICE": {"gold": 9, "ml": 0.4, "dl": [0.5, 0.6, 0.7], "paper": 0.4735}})
    assert rows == [{"aspect": "PRICE", "test gold": "9", "SYS-ML F1": 0.4, "SYS-DL F1": "60.00 ± 10.00",
                     "Paper F1 (Table 4)": 0.4735}]


@pytest.mark.skipif(not (RESULTS / "eval_dl_test.json").exists(), reason="test not evaluated")
def test_aspect_scores_read_every_aspect_and_seed(figures):
    scores = figures.aspect_scores()
    assert list(scores) == list(ASPECTS) and all(len(s["dl"]) == 3 for s in scores.values())


def test_summary_rows_give_ml_values_dl_mean_std_and_the_paper(figures):
    def metrics(f1):
        side = {"micro": {"f1": f1}, "macro_f1": f1}
        return {"stage1": {"exact": side, "partial": side}, "stage2_oracle": {"accuracy": f1, "macro_f1": f1},
                "triple_pipeline": {"exact": side}}
    ml, dl, paper = figures.summary_rows(metrics(0.5), [metrics(0.6), metrics(0.7), metrics(0.8)])
    assert ml["S1 exact micro F1"] == 0.5 and dl["S2 macro F1"] == "70.00 ± 10.00"
    assert (paper["S1 exact micro F1"], paper["triple exact macro F1"]) == (0.6589, 0.4570) and "S2 accuracy" not in paper


def test_e5_axis_keeps_every_change_and_label_room(figures):
    for changes in ([-0.89, -0.59, -0.62], [0.3, -0.5], [0.2, 0.4], [0.0, 0.0]):
        lo, hi = figures.e5_xlim(changes)
        assert lo < min(0, *changes) and hi > max(0, *changes)
    assert figures.e5_xlim([0.2, 0.4])[1] > 0.4 + 0.5  # room for the label right of a positive change


def test_e5_xlim_with_no_changes(figures):
    lo, hi = figures.e5_xlim([])  # only the full variant: no crash, a small range around zero
    assert lo < 0 < hi
