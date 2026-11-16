"""CSV + LaTeX tables and confusion-matrix figures for the report (spec §7.6)."""
import csv
from pathlib import Path
from typing import Sequence

# Thanh et al. (2021), best model, test set (spec §4.3). For reference next to our dev numbers.
PAPER = {
    "aspect": {"micro_p": 0.6496, "micro_r": 0.6685, "micro_f1": 0.6589, "macro_f1": 0.6276},
    "aspect_polarity": {"micro_p": 0.6178, "micro_r": 0.6299, "micro_f1": 0.6238, "macro_f1": 0.4570},
}
# The paper's Table 4, "Result per class for only aspect label" (test, exact). The paper does not say which
# model it comes from; its F1 mean (63.06) is not the 62.76 macro F1 of the best aspect model above.
PAPER_ASPECT_F1 = {
    "BATTERY": 0.7229, "CAMERA": 0.7643, "DESIGN": 0.6937, "FEATURES": 0.5905, "GENERAL": 0.6676,
    "PERFORMANCE": 0.6274, "PRICE": 0.4735, "SCREEN": 0.6723, "SER&ACC": 0.6346, "STORAGE": 0.4590,
}


def percent(value: float) -> str:
    """A fraction as the report prints it: 0.5906 -> "59.06"."""
    return f"{100 * value:.2f}"


def _fmt(value) -> str:
    if isinstance(value, float):
        return percent(value)
    return "" if value is None else str(value)


def _tex_escape(text: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        text = text.replace(a, b)
    return text


def write_table(rows: Sequence[dict], stem: str | Path, caption: str = "") -> None:
    """Write `stem`.csv and `stem`.tex, both with floats as percentages (2 decimals), as the report prints them.

    Floats are fractions; pass any other number (a hyperparameter such as C) as a string. Raw values stay in the
    results JSON."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0])
    with open(stem.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows({c: _fmt(row.get(c)) for c in columns} for row in rows)
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\begin{tabular}{l" + "r" * (len(columns) - 1) + "}", r"\toprule",
        " & ".join(_tex_escape(c) for c in columns) + r" \\", r"\midrule",
        *(" & ".join(_tex_escape(_fmt(row.get(c))) for c in columns) + r" \\" for row in rows),
        r"\bottomrule", r"\end{tabular}",
    ]
    if caption:
        lines.append(rf"\caption{{{_tex_escape(caption)}}}")
    lines += [rf"\label{{tab:{stem.name}}}", r"\end{table}", ""]
    stem.with_suffix(".tex").write_text("\n".join(lines), encoding="utf-8")


def pyplot():
    """matplotlib.pyplot on the non-interactive Agg backend: figures are only ever written to files."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_figure(fig, path: str | Path) -> None:
    """Write `fig` to `path` and close it; no timestamp in the file, so reruns give identical bytes."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None})
    pyplot().close(fig)


def plot_confusion(labels: Sequence[str], matrix: Sequence[Sequence[int]], path: str | Path, title: str = "") -> None:
    """Row-normalized heatmap with raw counts in the cells; rows are gold, columns predicted."""
    import numpy as np

    plt = pyplot()

    m = np.asarray(matrix, dtype=float)
    norm = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
    size = 0.55 * len(labels) + 2
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("gold")
    for i in range(len(labels)):
        for j in range(len(labels)):
            if m[i, j]:
                ax.text(j, i, int(m[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "black")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    save_figure(fig, path)
