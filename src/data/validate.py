"""Schema validation, span sorting, out-of-bounds clipping and whitespace trimming (spec §5.1, Q-1..Q-6).

Offsets always refer to the raw text (Q-4); nothing here normalizes the text itself.
"""
import json
import statistics
import unicodedata
from collections import Counter
from pathlib import Path

import regex

from src.utils import atomic_write

ASPECTS = (
    "BATTERY", "CAMERA", "DESIGN", "FEATURES", "GENERAL",
    "PERFORMANCE", "PRICE", "SCREEN", "SER&ACC", "STORAGE",
)
POLARITIES = ("POSITIVE", "NEGATIVE", "NEUTRAL")
LABELS = frozenset(f"{a}#{p}" for a in ASPECTS for p in POLARITIES)

WORD_CHAR = regex.compile(r"[\p{L}\p{M}\p{N}]")
LETTER = regex.compile(r"\p{L}")


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, records: list[dict]) -> None:
    """Atomic (see atomic_write): readers never see a partial file."""
    with atomic_write(path) as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def is_word_char(ch: str) -> bool:
    return bool(WORD_CHAR.match(ch))


def boundary_inside_word(text: str, pos: int) -> bool:
    """True if a span boundary at `pos` splits a run of letters/digits (Q-3)."""
    return 0 < pos < len(text) and is_word_char(text[pos - 1]) and is_word_char(text[pos])


def validate_record(rec: dict, rec_id: str, counts: Counter, log: list[dict]) -> dict | None:
    """Return a cleaned copy of `rec`, or None if the record itself is unusable.

    Cleaning: drop malformed spans, sort by start (Q-5), clip end to len(text) (Q-2),
    trim surrounding whitespace (P3), drop spans that become empty. Every change is counted.
    """
    text, labels = rec.get("text"), rec.get("labels")
    if not isinstance(text, str) or not isinstance(labels, list):
        counts["bad_records"] += 1
        log.append({"id": rec_id, "issue": "bad_record"})
        return None

    spans = []
    for item in labels:
        ok = (
            isinstance(item, list) and len(item) == 3
            and isinstance(item[0], int) and isinstance(item[1], int)
            and item[2] in LABELS and 0 <= item[0] < item[1]
        )
        if not ok:
            counts["bad_spans"] += 1
            log.append({"id": rec_id, "issue": "bad_span", "span": item})
            continue
        spans.append(list(item))

    if spans != sorted(spans, key=lambda s: (s[0], s[1])):
        counts["unsorted_records"] += 1
    spans.sort(key=lambda s: (s[0], s[1]))

    cleaned = []
    for start, end, label in spans:
        if end > len(text):
            counts["oob_clipped"] += 1
            log.append({"id": rec_id, "issue": "oob_clipped", "span": [start, end, label], "len": len(text)})
            end = len(text)
        new_start, new_end = start, end
        while new_start < new_end and text[new_start].isspace():
            new_start += 1
        while new_end > new_start and text[new_end - 1].isspace():
            new_end -= 1
        if (new_start, new_end) != (start, end):
            counts["whitespace_trimmed"] += 1
        if new_start >= new_end:
            counts["empty_dropped"] += 1
            log.append({"id": rec_id, "issue": "empty_dropped", "span": [start, end, label]})
            continue
        cleaned.append([new_start, new_end, label])

    for (_, end_a, _), (start_b, _, _) in zip(cleaned, cleaned[1:]):
        if start_b < end_a:
            counts["overlapping_pairs"] += 1
            log.append({"id": rec_id, "issue": "overlap", "spans": [end_a, start_b]})
    counts["spans_mid_word"] += sum(
        boundary_inside_word(text, s) or boundary_inside_word(text, e) for s, e, _ in cleaned
    )
    if unicodedata.normalize("NFC", text) != text:
        counts["non_nfc_records"] += 1
    if not cleaned:
        counts["records_without_spans"] += 1
    counts["records"] += 1
    counts["spans"] += len(cleaned)
    return {"id": rec_id, "text": text, "labels": cleaned}


def mid_word_spans_by_form(records: list[dict], forms: tuple[str, ...] = ("raw", "NFC", "NFD")) -> dict[str, int]:
    """Spans with an edge inside a word (Q-3) when the offsets are read against each Unicode form of the text (Q-4).

    Offsets are never moved, only the text is normalised, so the form with the fewest is the one they were made on.
    """
    out = {}
    for form in forms:
        texts = [r.get("text") for r in records]
        if form != "raw":
            texts = [unicodedata.normalize(form, t) if isinstance(t, str) else t for t in texts]
        counts = Counter()
        for idx, (rec, text) in enumerate(zip(records, texts)):
            validate_record({**rec, "text": text}, str(idx), counts, [])
        out[form] = counts["spans_mid_word"]
    return out


def describe(records: list[dict]) -> dict:
    """Dataset statistics of spec §3.3, computed on the raw records (labels clipped to the text)."""
    spans = [(r["text"], s, min(e, len(r["text"])), lab) for r in records for s, e, lab in r["labels"]]
    n_tokens = sorted(len(r["text"].split()) for r in records)
    span_lens = sorted(e - s for _, s, e, _ in spans)
    covered = sum(len({i for s, e, _ in r["labels"] for i in range(s, min(e, len(r["text"])))}) for r in records)

    def pct(values: list[int], q: float) -> int:
        return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]

    def no_diacritics(text: str) -> bool:
        letters = LETTER.findall(unicodedata.normalize("NFC", text))
        return bool(letters) and all(ch.isascii() for ch in letters)

    return {
        "comments": len(records),
        "spans": len(spans),
        "comments_without_spans": sum(not r["labels"] for r in records),
        "spans_per_comment_mean": round(len(spans) / len(records), 2),
        "spans_per_comment_max": max(len(r["labels"]) for r in records),
        "comment_tokens_median_p95_p99_max": [
            statistics.median(n_tokens), pct(n_tokens, 0.95), pct(n_tokens, 0.99), n_tokens[-1]
        ],
        "span_chars_median_max": [statistics.median(span_lens), span_lens[-1]],
        "char_coverage": round(covered / sum(len(r["text"]) for r in records), 4),
        "comments_without_diacritics": sum(no_diacritics(r["text"]) for r in records),
        "aspects": dict(Counter(lab.split("#")[0] for *_, lab in spans).most_common()),
        "polarities": dict(Counter(lab.split("#")[1] for *_, lab in spans).most_common()),
        "labels": dict(Counter(lab for *_, lab in spans).most_common()),
    }


def duplicate_texts(splits: dict[str, list[dict]]) -> dict:
    """Identical comment texts (exact string match) within each split and shared between splits (spec §7.4).

    `within`: copies beyond the first of a repeated text. `shared`: distinct texts found in both splits."""
    texts = {name: Counter(r.get("text") for r in records) for name, records in splits.items()}
    names = list(splits)
    return {
        "within": {name: sum(n - 1 for n in c.values()) for name, c in texts.items()},
        "shared": {f"{a}/{b}": len(texts[a].keys() & texts[b].keys())
                   for i, a in enumerate(names) for b in names[i + 1:]},
    }


def validate_split(records: list[dict], split: str) -> tuple[list[dict], dict, list[dict]]:
    """Clean one split. Returns (cleaned records, counters, per-issue log)."""
    counts, log, cleaned = Counter(), [], []
    for idx, rec in enumerate(records):
        out = validate_record(rec, f"{split}-{idx:05d}", counts, log)
        if out is not None:
            cleaned.append(out)
    return cleaned, dict(counts), log
