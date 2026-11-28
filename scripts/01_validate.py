"""Validate raw JSONL: schema, sort spans, clip out-of-bounds ends, trim whitespace (P3). Spec §5.1.

Writes data/interim/{split}.jsonl and reports/data_validation.json (counters of spec §3.5
plus the dataset statistics of §3.3, and the duplicate texts within and across splits of §7.4).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.validate import describe, duplicate_texts, load_jsonl, validate_split, write_jsonl  # noqa: E402

SPLITS = ("train", "dev", "test")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--out-dir", default="data/interim")
    parser.add_argument("--report", default="reports/data_validation.json")
    args = parser.parse_args()

    report, raws = {}, {}
    for split in SPLITS:
        raw = raws[split] = load_jsonl(Path(args.data_dir) / f"{split}.jsonl")
        cleaned, counts, log = validate_split(raw, split)
        write_jsonl(Path(args.out_dir) / f"{split}.jsonl", cleaned)
        report[split] = {"stats": describe(raw), "checks": counts, "log": log}
        print(f"{split:5} {counts}")
    report["duplicates"] = duplicate_texts(raws)
    print(f"duplicate texts {report['duplicates']}")

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
