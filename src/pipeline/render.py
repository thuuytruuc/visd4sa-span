"""Pure helpers for the web demo (spec §5.7): example selection, span highlighting, summary rows.

Kept out of app/ so they can be unit-tested without Streamlit.
"""
import html
from pathlib import Path
from typing import Sequence

from src.data.validate import load_jsonl
from src.utils import ROOT

# The same file and field 06_evaluate.py scores against, so the demo's gold matches the reported gold.
TEST_PATH = ROOT / "data" / "processed" / "test.jsonl"

# Background (translucent, readable on light and dark themes) and badge colour per polarity.
POLARITY_COLORS = {
    "POSITIVE": ("rgba(34, 160, 90, 0.22)", "#1f8a4c"),
    "NEGATIVE": ("rgba(220, 53, 69, 0.22)", "#c0392b"),
    "NEUTRAL": ("rgba(230, 160, 20, 0.25)", "#b7791f"),
}
UNKNOWN_COLORS = ("rgba(128, 128, 128, 0.22)", "#6c757d")
# Table column order for summary_rows() rows (their keys).
SUMMARY_COLUMNS = ["aspect", "polarity", "excerpt", "start", "end"]


def split_label(label: str) -> tuple[str, str]:
    aspect, _, polarity = label.partition("#")
    return aspect, polarity


def clean_spans(text: str, spans: Sequence[Sequence]) -> list[tuple[int, int, str]]:
    """Sort spans, clip them to the text and drop empty or overlapping ones (keeps the earlier span)."""
    out: list[tuple[int, int, str]] = []
    for s, e, label in sorted((int(s), int(e), str(label)) for s, e, label in spans):
        s, e = max(0, s), min(len(text), e)
        if s >= e or (out and s < out[-1][1]):
            continue
        out.append((s, e, label))
    return out


def highlight_html(text: str, spans: Sequence[Sequence]) -> str:
    """The comment as HTML: each span coloured by polarity with an aspect badge. All text is escaped."""
    parts, pos = [], 0
    for s, e, label in clean_spans(text, spans):
        aspect, polarity = split_label(label)
        bg, fg = POLARITY_COLORS.get(polarity, UNKNOWN_COLORS)
        parts.append(html.escape(text[pos:s]))
        parts.append(
            f'<mark style="background:{bg};color:inherit;border-radius:4px;padding:1px 3px;'
            f'box-decoration-break:clone;-webkit-box-decoration-break:clone" '
            f'title="{html.escape(label, quote=True)}">{html.escape(text[s:e])}'
            f'<span style="background:{fg};color:#fff;font-size:0.7em;font-weight:600;border-radius:3px;'
            f'padding:0 4px;margin-left:4px;vertical-align:middle;white-space:nowrap">'
            f"{html.escape(aspect)}</span></mark>"
        )
        pos = e
    parts.append(html.escape(text[pos:]))
    body = "".join(parts)
    return f'<div style="font-size:1.05rem;line-height:2.1;white-space:pre-wrap">{body}</div>'


def legend_html() -> str:
    items = "".join(
        f'<span style="background:{bg};border-left:4px solid {fg};padding:2px 8px;margin-right:8px;'
        f'border-radius:4px">{html.escape(pol)}</span>'
        for pol, (bg, fg) in POLARITY_COLORS.items()
    )
    return f'<div style="font-size:0.85rem">{items}</div>'


def summary_rows(text: str, spans: Sequence[Sequence]) -> list[dict]:
    """One row per span, in text order: aspect -> polarity -> excerpt."""
    rows = []
    for s, e, label in clean_spans(text, spans):
        aspect, polarity = split_label(label)
        rows.append({"aspect": aspect, "polarity": polarity, "excerpt": text[s:e], "start": s, "end": e})
    return rows


def load_examples(path: Path = TEST_PATH, k: int = 6, min_len: int = 40, max_len: int = 220) -> list[dict]:
    """Pick k short test comments greedily, in file order, to cover as many aspects, polarities and labels as possible.

    Read at runtime: the dataset has no license, so no comment is copied into the repo (spec §3.1).
    Gold is the `spans` field (validated, P3-snapped) that evaluation uses. Deterministic for a given file.
    The app finds an example's gold by its text, so a repeated text is considered once, and not at all if
    its rows disagree (evaluation scores every row; the demo could show only one). Returns [] if the file is missing.
    """
    try:
        rows = load_jsonl(path)
    except FileNotFoundError:  # not built yet (write_jsonl replaces it atomically, never partially)
        return []
    golds: dict[str, list] = {}  # text -> sorted gold spans of each of its rows, in file order of first occurrence
    for row in rows:
        golds.setdefault(row["text"], []).append(sorted(tuple(span) for span in row["spans"]))
    candidates = [
        {"text": text, "labels": clean_spans(text, spans[0])}
        for text, spans in golds.items()
        if min_len <= len(text) <= max_len and 2 <= len(spans[0]) <= 5 and all(s == spans[0] for s in spans)
    ]
    coverage = [_coverage(ex) for ex in candidates]
    chosen, seen = [], set()
    for _ in range(min(k, len(candidates))):
        best = max((i for i in range(len(candidates)) if i not in chosen),
                   key=lambda i: len(coverage[i] - seen))  # max() keeps the first on ties: file order
        chosen.append(best)
        seen |= coverage[best]
    return [candidates[i] for i in chosen]


def _coverage(example: dict) -> set[str]:
    """Aspects, polarities and full labels an example shows."""
    labels = {label for *_, label in example["labels"]}
    return labels | {part for label in labels for part in split_label(label)}


def format_ms(ms: float) -> str:
    """A duration short enough for a metric box, which cuts "1779 ms" to "1779 …" in a half-width column."""
    # Thresholds on the rounded value, so 999.7 ms is "1.0 s" (not "1000 ms") and 9.97 ms is "10 ms" (not "10.0 ms").
    if round(ms) >= 1000:
        return f"{ms / 1000:.1f} s"
    return f"{ms:.0f} ms" if round(ms, 1) >= 10 else f"{ms:.1f} ms"
