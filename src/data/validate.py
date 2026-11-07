"""Schema validation, span sorting, out-of-bounds clipping and whitespace trimming (spec §5.1, Q-1..Q-6).

Offsets always refer to the raw text (Q-4); nothing here normalizes the text itself.
"""
import contextlib
import glob
import json
import os
import shutil
import stat
import statistics
import time
import unicodedata
import uuid
from collections import Counter
from pathlib import Path

import regex

ASPECTS = (
    "BATTERY", "CAMERA", "DESIGN", "FEATURES", "GENERAL",
    "PERFORMANCE", "PRICE", "SCREEN", "SER&ACC", "STORAGE",
)
POLARITIES = ("POSITIVE", "NEGATIVE", "NEUTRAL")
LABELS = frozenset(f"{a}#{p}" for a in ASPECTS for p in POLARITIES)

_WINDOWS = os.name == "nt"  # module-level, so tests can exercise the Windows paths
WORD_CHAR = regex.compile(r"[\p{L}\p{M}\p{N}]")
LETTER = regex.compile(r"\p{L}")


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, records: list[dict]) -> None:
    """Write atomically: readers (the running web demo) see the old file or the new one, never a partial one,
    even after a crash. A symlink at `path` is written through, and an existing file keeps its permissions."""
    path = Path(path).resolve()  # the real file, so a symlink is kept and the replace stays on its filesystem
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")  # unique per call, even across threads
    try:
        with open(tmp, "x", encoding="utf-8") as f:  # "x": exclusive; created with the usual umask permissions
            # "Now" by the clock that stamps files in this folder (a file server's, on network storage).
            _remove_stale_temps(path, now=os.fstat(f.fileno()).st_mtime)
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())  # data on disk before the rename, so a crash can't leave an empty file
        if path.exists():
            shutil.copymode(path, tmp)
        _replace(tmp, path)
    finally:
        with contextlib.suppress(FileNotFoundError):  # gone after a successful replace
            _unlink(tmp)


def _remove_stale_temps(path: Path, now: float, max_age: float = 3600) -> None:
    """Delete temp files that writers killed outright (SIGKILL, OOM, preemption) left next to `path`.
    Only old regular files: a younger one may belong to a writer that is still running, and a symlink
    is not ours (lstat, so its target is never looked at or touched)."""
    for tmp in path.parent.glob(f".{glob.escape(path.name)}.*.tmp"):
        with contextlib.suppress(OSError):  # best effort: another writer may remove it first, or it may be locked
            info = tmp.lstat()
            if stat.S_ISREG(info.st_mode) and info.st_mtime < now - max_age:
                _unlink(tmp)


def _unlink(path: Path) -> None:
    """Delete a file, even a read-only one on Windows (copymode can make the temp file read-only)."""
    try:
        path.unlink()
    except PermissionError:
        if not _WINDOWS:
            raise
        path.chmod(stat.S_IWRITE)  # Windows refuses to delete read-only files; POSIX never needs this
        path.unlink()


def _replace(src: Path, dst: Path, attempts: int = 10) -> None:
    """os.replace, retried on Windows, where it fails while another process (the demo) has `dst` open."""
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if not _WINDOWS or attempt == attempts - 1:
                raise
            time.sleep(0.1)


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


def validate_split(records: list[dict], split: str) -> tuple[list[dict], dict, list[dict]]:
    """Clean one split. Returns (cleaned records, counters, per-issue log)."""
    counts, log, cleaned = Counter(), [], []
    for idx, rec in enumerate(records):
        out = validate_record(rec, f"{split}-{idx:05d}", counts, log)
        if out is not None:
            cleaned.append(out)
    return cleaned, dict(counts), log
