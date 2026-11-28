"""The representation comparison (scripts/10_representations.py): features and pooling, without PhoBERT weights."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def reprs():
    spec = importlib.util.spec_from_file_location("representations", ROOT / "scripts" / "10_representations.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bow_is_binary_and_keeps_the_aspect(reprs):
    X = [("BATTERY", "pin pin trâu"), ("PRICE", "giá rẻ"), ("BATTERY", "pin yếu")]
    F = reprs.make_bow().fit_transform(X)
    assert set(np.unique(F.toarray())) <= {0, 1}  # presence, not counts: "pin" twice is still 1
    assert F.shape[0] == 3 and F[:, -2:].sum() == 3  # one aspect one-hot per row, two aspects seen


def test_mean_pool_ignores_padding(reprs):
    torch = pytest.importorskip("torch")
    hidden = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]])
    mask = torch.tensor([[1, 1, 0]])
    assert reprs.mean_pool(hidden, mask).tolist() == [[2.0, 3.0]]


def test_select_lr_keeps_the_best_c_and_the_whole_grid(reprs):
    rng = np.random.default_rng(0)
    F = rng.normal(size=(60, 4))
    y = ["POSITIVE" if v > 0 else "NEGATIVE" for v in F[:, 0]]
    y[0], y[1] = "NEUTRAL", "NEUTRAL"
    out = reprs.select_lr(F, y, F, y, [0.01, 1.0], seed=0)
    assert [row["C"] for row in out["grid"]] == [0.01, 1.0]
    assert out["dev"]["macro_f1"] == max(row["macro_f1"] for row in out["grid"])


def test_table_rows_add_the_fine_tuned_reference(reprs):
    s = {"accuracy": 0.9, "macro_f1": 0.8, "per_class": {"NEUTRAL": {"f1": 0.6}}}
    ft = {k: {"mean": 0.95, "std": 0.01} for k in ("accuracy", "macro F1", "NEUTRAL F1")}
    rows = reprs.table_rows({"tfidf": {"C": 10, "dev": s}}, {"tfidf": 123}, ft)
    assert rows[0]["macro F1"] == 0.8 and rows[0]["features"] == "123"
    assert rows[1]["macro F1"] == "95.00 ± 1.00"
