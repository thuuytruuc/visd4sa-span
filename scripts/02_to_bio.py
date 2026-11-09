"""Aligned tokenization on raw text (P2), boundary snapping (P3), BIO tagging + round-trip check. Spec §5.2.

Reads data/interim/{split}.jsonl (from 01_validate.py) and writes data/interim/{split}.bio.jsonl
with tokens [text, start, end], stage-1 tags and the P3-cleaned spans. reports/bio_conversion.json
holds the counts, every snap and round-trip mismatch, and how many gold boundaries an
inference-mode tokenizer (no gold cuts) cannot reach, with and without the glued-word split.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.segment import load_syllables  # noqa: E402
from src.data.to_bio import bio_to_spans, snap_boundaries, spans_to_bio  # noqa: E402
from src.data.tokenize import tokenize  # noqa: E402
from src.data.validate import load_jsonl, write_jsonl  # noqa: E402

SPLITS = ("train", "dev", "test")


def unreachable_boundaries(text: str, spans: list[list], split_glued: bool) -> int:
    """Gold boundaries that fall inside a token when tokenizing without gold cuts."""
    edges = set()
    for tok in tokenize(text, split_glued=split_glued):
        edges.update((tok.start, tok.end))
    return sum(pos not in edges for s, e, _ in spans for pos in (s, e))


def convert_split(records: list[dict], syllables: frozenset[str]) -> tuple[list[dict], dict, list, list]:
    counts, snaps, mismatches, out = Counter(), [], [], []
    for rec in records:
        text = rec["text"]
        spans, snap_counts = snap_boundaries(text, rec["labels"], syllables, snaps, rec["id"])
        counts.update(snap_counts)
        tokens = tokenize(text, cut_points=[p for s, e, _ in spans for p in (s, e)])
        tags = spans_to_bio(tokens, spans)
        gold = [(s, e, label.split("#")[0]) for s, e, label in spans]
        decoded = bio_to_spans(tokens, tags)
        counts["spans"] += len(gold)
        if decoded == gold:
            counts["roundtrip_ok_records"] += 1
        else:
            counts["roundtrip_bad_records"] += 1
            mismatches.append({"id": rec["id"], "gold": gold, "decoded": decoded})
        counts["boundaries"] += 2 * len(spans)
        counts["unreachable_boundaries"] += unreachable_boundaries(text, spans, split_glued=True)
        counts["unreachable_boundaries_no_glued_split"] += unreachable_boundaries(text, spans, split_glued=False)
        counts["tokens"] += len(tokens)
        out.append({
            "id": rec["id"], "text": text,
            "tokens": [list(t) for t in tokens], "tags": tags, "spans": spans,
        })
    return out, dict(counts), snaps, mismatches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/interim")
    parser.add_argument("--report", default="reports/bio_conversion.json")
    args = parser.parse_args()

    syllables = load_syllables()
    report = {"syllable_vocab_size": len(syllables)}
    for split in SPLITS:
        records = load_jsonl(Path(args.data_dir) / f"{split}.jsonl")
        out, counts, snaps, mismatches = convert_split(records, syllables)
        write_jsonl(Path(args.data_dir) / f"{split}.bio.jsonl", out)
        report[split] = {"counts": counts, "snaps": snaps, "roundtrip_mismatches": mismatches}
        print(f"{split:5} {counts}")

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
