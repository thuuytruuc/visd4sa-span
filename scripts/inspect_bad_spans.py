"""Which Unicode form the gold offsets were made on (spec §3.5, Q-4).

Counts, for every split and in all, the spans with an edge inside a word when the unchanged offsets are read against
the raw text, its NFC and its NFD form. The fewest is on the raw text, so labels are placed on the raw text and NFC
comes after (P1). Writes reports/offset_forms.json (counts only, no text).
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.validate import load_jsonl, mid_word_spans_by_form  # noqa: E402
from src.utils import atomic_write  # noqa: E402

SPLITS = ("train", "dev", "test")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--report", default="reports/offset_forms.json")
    args = parser.parse_args()

    report, total = {}, Counter()
    for split in SPLITS:
        report[split] = mid_word_spans_by_form(load_jsonl(Path(args.data_dir) / f"{split}.jsonl"))
        total.update(report[split])
        print(f"{split:5} spans with an edge inside a word: {report[split]}")
    report["all"] = dict(total)
    print(f"all   {report['all']}")
    with atomic_write(args.report) as f:
        f.write(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
