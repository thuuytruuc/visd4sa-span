"""Report figures from saved results (spec §7.6), with no model run:

- reports/tables/test_summary.{csv,tex}: the headline test table, both systems and the paper, one row per metric.
- reports/figures/test_aspect_f1.pdf and reports/tables/test_aspect_f1.{csv,tex}: step-1 exact F1 per aspect
  on test for SYS-ML, SYS-DL (mean ± std over the seeds) and the paper's Table 4 (spec §7.1).
  Reads eval_ml_test.json and eval_dl_test_<seed>.json for the seeds in eval_dl_test.json.
- reports/figures/dev_e5_ablation.pdf: E5, the change in the CRF's exact micro F1 on dev when one
  preprocessing step is removed. Reads e5_crf_dev.json.

Colors are the first three slots of the validated categorical palette; the paper's bars are also hatched,
so the figure reads in black and white.
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.validate import ASPECTS  # noqa: E402
from src.eval.tables import PAPER, PAPER_ASPECT_F1, pyplot, save_figure, write_table  # noqa: E402
from src.utils import RESULTS_DIR, ROOT  # noqa: E402

FIGURES = ROOT / "reports" / "figures"
TABLES = ROOT / "reports" / "tables"
COLORS = {"ml": "#2a78d6", "dl": "#eb6834", "paper": "#1baf7a"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
E5_LABELS = {"no_glued_split": "(a) without glued-word split",
             "words": "(b) words instead of syllables", "no_nfc": "(c) without NFC"}


def load(name: str) -> dict:
    return json.loads((RESULTS_DIR / f"{name}.json").read_text(encoding="utf-8"))


def aspect_scores() -> dict:
    """Per aspect: test gold count, SYS-ML F1, SYS-DL F1 per seed, paper F1 (fractions)."""
    ml = load("eval_ml_test")["metrics"]["stage1"]["exact"]["per_label"]
    seeds = load("eval_dl_test")["config"]["seeds"]
    dl = [load(f"eval_dl_test_{s}")["metrics"]["stage1"]["exact"]["per_label"] for s in seeds]
    return {a: {"gold": ml[a]["gold"], "ml": ml[a]["f1"], "dl": [d[a]["f1"] for d in dl], "paper": PAPER_ASPECT_F1[a]}
            for a in ASPECTS}


def aspect_rows(scores: dict) -> list[dict]:
    return [{"aspect": a, "test gold": str(s["gold"]), "SYS-ML F1": s["ml"],
             "SYS-DL F1": f"{100 * statistics.mean(s['dl']):.2f} ± {100 * statistics.stdev(s['dl']):.2f}",
             "Paper F1 (Table 4)": s["paper"]} for a, s in scores.items()]


SUMMARY = {  # column -> how to read it from a 06_evaluate metrics record
    "step 1 exact micro F1": lambda m: m["stage1"]["exact"]["micro"]["f1"],
    "step 1 exact macro F1": lambda m: m["stage1"]["exact"]["macro_f1"],
    "step 1 partial micro F1": lambda m: m["stage1"]["partial"]["micro"]["f1"],
    "step 2 accuracy": lambda m: m["stage2_oracle"]["accuracy"],
    "step 2 macro F1": lambda m: m["stage2_oracle"]["macro_f1"],
    "triple exact micro F1": lambda m: m["triple_pipeline"]["exact"]["micro"]["f1"],
    "triple exact macro F1": lambda m: m["triple_pipeline"]["exact"]["macro_f1"],
}


def summary_rows(ml: dict, dl: list[dict]) -> list[dict]:
    """Both systems on test, both steps and the triples; SYS-DL as mean ± sample std over its seeds; the paper's
    Aspect and Aspect-polarity rows (its polarity-only setting is a different task, so S2 stays empty)."""
    rows = [{"system": "SYS-ML (CRF + LR)", **{c: get(ml) for c, get in SUMMARY.items()}},
            {"system": f"SYS-DL (PhoBERT, {len(dl)} seeds)",
             **{c: f"{100 * statistics.mean(v):.2f} ± {100 * statistics.stdev(v):.2f}"
                for c, get in SUMMARY.items() for v in [[get(m) for m in dl]]}}]
    a, ap = PAPER["aspect"], PAPER["aspect_polarity"]
    rows.append({"system": "Paper (BiLSTM-CRF)", "step 1 exact micro F1": a["micro_f1"], "step 1 exact macro F1": a["macro_f1"],
                 "triple exact micro F1": ap["micro_f1"], "triple exact macro F1": ap["macro_f1"]})
    return rows


def transpose(rows: list[dict], key: str, first: str) -> list[dict]:
    """One row per column of `rows` and one column per row (named by its `key`), so a wide table fits the page."""
    columns = [c for c in rows[0] if c != key]
    return [{first: c, **{r[key]: r.get(c, "") for r in rows}} for c in columns]


def _style(ax, grid_axis: str) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_aspects(scores: dict, path: Path) -> None:
    plt = pyplot()
    aspects = list(scores)[::-1]  # first aspect on top
    h = 0.26
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    for k, (key, label) in enumerate((("ml", "SYS-ML (CRF)"), ("dl", "SYS-DL (PhoBERT), mean ± std"),
                                      ("paper", "Paper, Table 4"))):
        ys = [i + (1 - k) * h for i in range(len(aspects))]
        if key == "dl":
            vals = [100 * statistics.mean(scores[a]["dl"]) for a in aspects]
            err = [100 * statistics.stdev(scores[a]["dl"]) for a in aspects]
        else:
            vals, err = [100 * scores[a][key] for a in aspects], None
        ax.barh(ys, vals, height=h - 0.03, color=COLORS[key], label=label, xerr=err,
                error_kw={"ecolor": INK, "elinewidth": 0.8, "capsize": 1.5},
                hatch="////" if key == "paper" else None, edgecolor="white", linewidth=0.6)
    ax.set_yticks(range(len(aspects)), [f"{a} ({scores[a]['gold']})" for a in aspects])
    ax.set_xlim(0, 100)
    ax.set_xlabel("stage-1 exact F1 on test (%)", color=INK, fontsize=9)
    _style(ax, "x")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, frameon=False, fontsize=8)
    fig.text(0.01, 0.005, "Number of test gold spans in brackets. The paper does not say which model Table 4 reports.",
             fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    save_figure(fig, path)


def e5_xlim(changes: list[float]) -> tuple[float, float]:
    """x range of the E5 chart: zero and every change, plus room for each label on the side away from zero."""
    span = max((abs(c) for c in changes), default=0.0)
    span = max(span, 0.1)
    lo, hi = min([0.0, *changes]), max([0.0, *changes])
    return (lo - 1.6 * span if lo < 0 else -0.15 * span), (hi + 1.6 * span if hi > 0 else 0.15 * span)


def plot_e5(variants: dict, path: Path) -> None:
    plt = pyplot()
    base = variants["full"]["scores"]["exact"]["micro"]["f1"]
    names = [v for v in E5_LABELS if v in variants][::-1]
    if not names:
        sys.exit("e5_crf_dev.json holds only the full variant: run 08_ablation_e5.py with the variants to plot")
    changes = [100 * (variants[v]["scores"]["exact"]["micro"]["f1"] - base) for v in names]
    fig, ax = plt.subplots(figsize=(6.2, 2.3))
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.hlines(range(len(names)), changes, 0, color=COLORS["ml"], linewidth=2)
    ax.plot(changes, range(len(names)), "o", color=COLORS["ml"], markersize=7, markeredgecolor="white")
    for i, (v, c) in enumerate(zip(names, changes)):
        ax.annotate(f"{c:+.2f} pp, {variants[v]['dev_unreachable_boundaries']} unreachable boundaries", (c, i),
                    xytext=(-8 if c < 0 else 8, 0), textcoords="offset points", ha="right" if c < 0 else "left",
                    va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(names)), [E5_LABELS[v] for v in names])
    ax.set_xlim(*e5_xlim(changes))
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlabel(f"change in dev exact micro F1 (pp) vs full pipeline: {100 * base:.2f}, "
                  f"{variants['full']['dev_unreachable_boundaries']} unreachable", color=INK, fontsize=8.5)
    _style(ax, "x")
    fig.tight_layout()
    save_figure(fig, path)


def main() -> None:
    seeds = load("eval_dl_test")["config"]["seeds"]
    n = len(seeds)
    rows = summary_rows(load("eval_ml_test")["metrics"], [load(f"eval_dl_test_{s}")["metrics"] for s in seeds])
    write_table(transpose(rows, "system", "metric"), TABLES / "test_summary",
                "Test results of both systems. Step 1: span + aspect; step 2: polarity on gold spans; "
                f"triple: end-to-end pipeline. SYS-DL: mean ± std over {n} seeds")
    scores = aspect_scores()
    write_table(aspect_rows(scores), TABLES / "test_aspect_f1",
                f"Step-1 exact F1 per aspect on test: SYS-ML, SYS-DL (mean ± std over {n} seeds) and the paper's Table 4")
    plot_aspects(scores, FIGURES / "test_aspect_f1.pdf")
    plot_e5(load("e5_crf_dev")["metrics"]["variants"], FIGURES / "dev_e5_ablation.pdf")
    print("wrote reports/figures/{test_aspect_f1,dev_e5_ablation}.pdf and reports/tables/test_{summary,aspect_f1}.{csv,tex}")


if __name__ == "__main__":
    main()
