"""Token-level NFC normalization (P1) and VnCoreNLP word segmentation within span boundaries (P4). Spec §5.3.

Reads data/interim/{split}.bio.jsonl (from 02_to_bio.py) and writes data/processed/{split}.jsonl:

- gold mode (training labels, evaluation): `tokens` [text, start, end] with gold cuts, `nfc`,
  `tags`, `spans`, `words` (token indices per word, segmented per chunk between span boundaries)
  and `word_text` (PhoBERT input form, e.g. "kiểu_dáng", in VnCoreNLP's spelling, which moves
  old-style tone marks: "khóa" -> "khoá"; VnCoreNLP also segmented PhoBERT's pretraining data);
- `infer`: the same fields for inference mode (no gold cuts, whole comment segmented at once),
  so the GPU box, which has no Java, can read the segmentation instead of running VnCoreNLP.

reports/preprocess.json holds counts only.
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.normalize import normalize_tokens  # noqa: E402
from src.data.segment import chunk_starts, segment_tokens, word_texts  # noqa: E402
from src.data.tokenize import tokenize  # noqa: E402
from src.data.validate import load_jsonl, write_jsonl  # noqa: E402

SPLITS = ("train", "dev", "test")


def preprocess_record(rec: dict, segmenter: str, counts: Counter, infer_counts: Counter) -> dict:
    nfc = normalize_tokens(rec["tokens"])
    counts["tokens"] += len(nfc)
    counts["tokens_changed_by_nfc"] += sum(n != t[0] for n, t in zip(nfc, rec["tokens"]))
    cuts = [p for s, e, _ in rec["spans"] for p in (s, e)]
    starts = chunk_starts([t[1:] for t in rec["tokens"]], cuts)
    words, forms = segment_tokens(nfc, starts, segmenter, counts)

    infer_tokens = tokenize(rec["text"])
    infer_nfc = normalize_tokens(infer_tokens)
    infer_counts["tokens"] += len(infer_nfc)
    infer_words, infer_forms = segment_tokens(infer_nfc, [0], segmenter, infer_counts)
    # Gold boundaries an inference-mode word-level model cannot reach (inside a token or a word).
    edges = {p for w in infer_words for p in (infer_tokens[w[0]].start, infer_tokens[w[-1]].end)}
    infer_counts["gold_boundaries"] += len(cuts)
    infer_counts["unreachable_boundaries_word_level"] += sum(c not in edges for c in cuts)
    return {
        "id": rec["id"], "text": rec["text"],
        "tokens": rec["tokens"], "nfc": nfc, "tags": rec["tags"], "spans": rec["spans"],
        "words": words, "word_text": word_texts(forms, words),
        "infer": {
            "tokens": [list(t) for t in infer_tokens], "nfc": infer_nfc,
            "words": infer_words, "word_text": word_texts(infer_forms, infer_words),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segmenter", choices=["vncorenlp", "underthesea"], default="vncorenlp")
    parser.add_argument("--data-dir", default="data/interim")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--report", default="reports/preprocess.json")
    args = parser.parse_args()

    report = {"segmenter": args.segmenter}
    for split in SPLITS:
        t0 = time.perf_counter()
        counts, infer_counts = Counter(), Counter()
        records = load_jsonl(Path(args.data_dir) / f"{split}.bio.jsonl")
        out = [preprocess_record(rec, args.segmenter, counts, infer_counts) for rec in records]
        write_jsonl(Path(args.out_dir) / f"{split}.jsonl", out)
        multi = sum(len(w) > 1 for rec in out for w in rec["words"])
        counts["multi_syllable_words"] = multi
        report[split] = {"gold": dict(counts), "infer": dict(infer_counts)}
        print(f"{split:5} {time.perf_counter() - t0:.0f}s gold {dict(counts)}\n      infer {dict(infer_counts)}")

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2))
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
