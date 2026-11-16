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
