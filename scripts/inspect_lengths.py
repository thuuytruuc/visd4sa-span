"""Longest comment in PhoBERT subwords, against the 256 limit (spec §3.5, Q-7).

Encodes every processed comment as step 1 does (<s> subwords </s>, VnCoreNLP words), both in gold mode (word_text, the
training input) and in inference mode (infer.word_text, the input at evaluation), with no length limit, and records
the longest and how many exceed the limit, per split. Whitespace tokens understate the length, since BPE splits words.
Writes reports/phobert_lengths.json (counts only, no text).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.validate import load_jsonl  # noqa: E402
from src.models.phobert_token import encode_words  # noqa: E402
from src.utils import ROOT, atomic_write  # noqa: E402

SPLITS = ("train", "dev", "test")


def lengths(tokenizer, word_lists: list[list[str]]) -> list[int]:
    return [len(encode_words(tokenizer, words, max_length=10**9).input_ids) for words in word_lists]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "processed"))
    parser.add_argument("--model", default="vinai/phobert-base")
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--report", default=str(ROOT / "reports" / "phobert_lengths.json"))
    args = parser.parse_args()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    report = {"model": args.model, "limit": args.limit}
    for split in SPLITS:
        records = load_jsonl(Path(args.data_dir) / f"{split}.jsonl")
        report[split] = {}
        for mode, words in (("gold", [r["word_text"] for r in records]), ("infer", [r["infer"]["word_text"] for r in records])):
            n = lengths(tokenizer, words)
            report[split][mode] = {"comments": len(n), "longest": max(n), "over_limit": sum(x > args.limit for x in n)}
        print(f"{split:5} {report[split]}")
    report["longest"] = max(report[s][m]["longest"] for s in SPLITS for m in ("gold", "infer"))
    report["over_limit"] = sum(report[s][m]["over_limit"] for s in SPLITS for m in ("gold", "infer"))
    with atomic_write(args.report) as f:
        f.write(json.dumps(report, indent=2) + "\n")
    print(f"longest {report['longest']} subwords, {report['over_limit']} over {args.limit}; wrote {args.report}")


if __name__ == "__main__":
    main()
