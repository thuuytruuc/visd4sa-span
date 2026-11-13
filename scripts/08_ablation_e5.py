"""Ablation E5 (spec §6): how much each preprocessing step adds to the CRF's stage-1 exact span F1 on dev.

Each variant changes one step, in training and in inference alike, and is trained on train and scored on
dev in inference mode exactly as E1 is (04_train_stage1.py):

- full            the E1 CRF: NFC tokens (P1), glued-word split (P2), one unit per syllable.
                  Must reproduce E1's dev score, or nothing is written.
- no_glued_split  E5(a): P2 without the glued-word split ("tốtPin" stays one token).
- words           E5(b): the CRF tags VnCoreNLP words (P4) instead of syllables. A word's tag is its first
                  syllable's tag; predicted word tags go back to syllables (B on the first, I on the rest),
                  as for PhoBERT.
- no_nfc          E5(c): features read the raw token text instead of its NFC form (P1 off).

Every variant uses E1's selected c1/c2 and its max_iter (reports/results/e1_crf_dev.json), so differences
come from the preprocessing alone. The table also counts, per variant, the dev gold span boundaries that fall inside a
unit in inference mode: no tagger over those units can predict such a boundary exactly.

Writes reports/results/e5_crf_dev.json and reports/tables/dev_e5_ablation.{csv,tex}; the models go to
checkpoints/crf_e5/ (not committed). `--limit` is a debug run (e5_crf_dev_debug, no table).
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.normalize import normalize_tokens  # noqa: E402
from src.data.to_bio import bio_to_spans, spans_to_bio, tags_to_word_tags, word_tags_to_tags  # noqa: E402
from src.data.tokenize import Token, tokenize  # noqa: E402
from src.data.validate import load_jsonl  # noqa: E402
from src.eval.tables import write_table  # noqa: E402
from src.features.crf_features import sent_features  # noqa: E402
from src.utils import RESULTS_DIR, ROOT, save_run  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
CHECKPOINTS = ROOT / "checkpoints"
TABLES = ROOT / "reports" / "tables"
VARIANTS = {
    "full": "Full: NFC (P1), glued-word split (P2), syllables",
    "no_glued_split": "E5(a) without the glued-word split",
    "words": "E5(b) words (P4) instead of syllables",
    "no_nfc": "E5(c) without NFC",
}


class View(NamedTuple):
    """One comment as a CRF variant sees it: the units it tags and the syllable tokens they cover."""
    tokens: list[Token]  # syllable tokens, offsets in the raw text
    units: list[str]  # what the features read: one text per unit
    groups: list[list[int]]  # token indices of each unit

    def offsets(self) -> list[tuple[int, int]]:
        return [(self.tokens[g[0]].start, self.tokens[g[-1]].end) for g in self.groups]


def view(rec: dict, variant: str, mode: str) -> View:
    """The units of a processed record. `mode` "gold" has the gold cuts (training); "infer" has none."""
    src = rec if mode == "gold" else rec["infer"]
    if variant == "no_glued_split":  # retokenized: the only variant whose tokens differ from data/processed
        cuts = [p for s, e, _ in rec["spans"] for p in (s, e)] if mode == "gold" else []
        tokens = tokenize(rec["text"], cuts, split_glued=False)
        return View(tokens, normalize_tokens(tokens), [[i] for i in range(len(tokens))])
    tokens = [Token(*t) for t in src["tokens"]]
    if variant == "words":
        return View(tokens, list(src["word_text"]), [list(w) for w in src["words"]])
    texts = [t.text for t in tokens] if variant == "no_nfc" else list(src["nfc"])
    return View(tokens, texts, [[i] for i in range(len(tokens))])


def unit_tags(rec: dict, variant: str, v: View) -> list[str]:
    """Training labels of a gold-mode view: each unit gets its first syllable's tag."""
    tags = spans_to_bio(v.tokens, rec["spans"]) if variant == "no_glued_split" else rec["tags"]
    return tags_to_word_tags(tags, v.groups)


def features(v: View) -> list[dict]:
    return sent_features(v.units, v.offsets())


def decode(v: View, tags: list[str]) -> list[tuple[int, int, str]]:
    """Predicted unit tags -> syllable tags -> (start, end, aspect) in the raw text."""
    return bio_to_spans(v.tokens, word_tags_to_tags(tags, v.groups, len(v.tokens)))


def unreachable(rec: dict, v: View) -> int:
    """Gold boundaries of `rec` that are not a unit edge of `v`."""
    edges = {p for edge in v.offsets() for p in edge}
    return sum(p not in edges for s, e, _ in rec["spans"] for p in (s, e))


def run_variant(variant: str, c1: float, c2: float, max_iter: int, limit: int | None, model_path: str) -> dict:
    """Train one variant on train and score it on dev in inference mode."""
    from src.eval.span_metrics import stage1_scores
    from src.models.crf import CRFTagger

    t0 = time.perf_counter()
    train = load_jsonl(PROCESSED / "train.jsonl")[:limit]
    dev = load_jsonl(PROCESSED / "dev.jsonl")
    train_views = [view(rec, variant, "gold") for rec in train]
    tagger = CRFTagger(c1, c2, max_iter, model_path).fit(
        [features(v) for v in train_views], [unit_tags(rec, variant, v) for rec, v in zip(train, train_views)])
    dev_views = [view(rec, variant, "infer") for rec in dev]
    predicted = [decode(v, tags) for v, tags in zip(dev_views, tagger.predict([features(v) for v in dev_views]))]
    return {
        "variant": variant, "scores": stage1_scores([rec["spans"] for rec in dev], predicted),
        "train_units": sum(len(v.units) for v in train_views), "dev_units": sum(len(v.units) for v in dev_views),
        "dev_gold_boundaries": sum(2 * len(rec["spans"]) for rec in dev),
        "dev_unreachable_boundaries": sum(unreachable(rec, v) for rec, v in zip(dev, dev_views)),
        "model_path": Path(model_path).relative_to(ROOT).as_posix(), "seconds": round(time.perf_counter() - t0),
    }


def table_rows(results: dict) -> list[dict]:
    """One row per variant; the change is in percentage points of exact micro F1 against the full pipeline."""
    base = results["full"]["scores"]["exact"]["micro"]["f1"] if "full" in results else None
    rows = []
    for variant, r in results.items():
        ex, partial = r["scores"]["exact"], r["scores"]["partial"]
        rows.append({
            "variant": VARIANTS[variant],
            "exact micro P": ex["micro"]["precision"], "exact micro R": ex["micro"]["recall"],
            "exact micro F1": ex["micro"]["f1"],
            "change": "" if base is None or variant == "full" else f"{100 * (ex['micro']['f1'] - base):+.2f}",
            "exact macro F1": ex["macro_f1"], "partial micro F1": partial["micro"]["f1"],
            "unreachable boundaries": str(r["dev_unreachable_boundaries"]),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS),
                        help="a real run needs full: it is the baseline every change is measured against")
    parser.add_argument("--limit", type=int, default=None, help="use only the first N training comments (debug run)")
    parser.add_argument("--jobs", type=int, default=4, help="variants trained in parallel (1: in this process)")
    args = parser.parse_args()

    variants = list(dict.fromkeys(args.variants))  # a repeated variant would train twice into one checkpoint
    debug = args.limit is not None
    if not debug and "full" not in variants:  # checked before training: the results and table would lose their baseline
        sys.exit("a real run must include the full variant: it is checked against E1 and is the baseline of every "
                 "change, and the results file and table it writes replace the existing ones (--limit for a debug run)")
    e1 = json.loads((RESULTS_DIR / "e1_crf_dev.json").read_text(encoding="utf-8"))
    # Every setting is E1's own, so the full variant can reproduce it and the variants differ only in preprocessing.
    c1, c2, max_iter = e1["config"]["selected"]["c1"], e1["config"]["selected"]["c2"], e1["config"]["max_iter"]
    model_dir = CHECKPOINTS / ("crf_e5_debug" if debug else "crf_e5")
    jobs = [(v, c1, c2, max_iter, args.limit, str(model_dir / f"{v}.crfsuite")) for v in variants]
    print(f"E5 on dev: {', '.join(variants)} with E1's c1={c1} c2={c2}, max_iter {max_iter}", flush=True)

    results = {}
    if args.jobs > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            done = list(pool.map(run_variant, *zip(*jobs)))
    else:
        done = [run_variant(*job) for job in jobs]
    for r in done:
        results[r["variant"]] = r
        ex = r["scores"]["exact"]
        print(f"{r['variant']:15} exact micro F1 {ex['micro']['f1']:.4f} macro {ex['macro_f1']:.4f} | "
              f"unreachable {r['dev_unreachable_boundaries']}/{r['dev_gold_boundaries']} ({r['seconds']}s)")

    if not debug and "full" in results:  # the baseline row must be E1 itself, or the changes mean nothing
        e1_f1 = e1["metrics"]["dev"]["infer"]["exact"]["micro"]["f1"]
        now = results["full"]["scores"]["exact"]["micro"]["f1"]
        if abs(now - e1_f1) > 1e-9:
            sys.exit(f"the full variant scores {now:.6f} but E1's CRF scored {e1_f1:.6f}: the ablation does not "
                     "reproduce E1, so nothing was written")
    path = save_run(
        "e5_crf_dev_debug" if debug else "e5_crf_dev",
        {"model": "crf", "c1": c1, "c2": c2, "max_iter": max_iter, "limit": args.limit,
         "variants": variants, "selection": "E1's selected c1/c2 and max_iter for every variant; dev, inference mode"},
        {"variants": results},
    )
    if not debug:
        write_table(table_rows(results), TABLES / "dev_e5_ablation",
                    "E5: preprocessing ablation, CRF stage 1 on dev (inference mode); change in exact micro F1 vs full")
    print(f"wrote {path.relative_to(ROOT)}" + ("" if debug else " and reports/tables/dev_e5_ablation.{csv,tex}"))


if __name__ == "__main__":
    main()
