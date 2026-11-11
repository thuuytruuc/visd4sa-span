"""Span <-> BIO conversion with round-trip check and boundary snapping (P3, spec §5.2).

Stage-1 tags carry only the aspect (B-BATTERY, I-BATTERY, ..., O); polarity stays on the span.
"""
import unicodedata
from collections import Counter
from typing import Sequence

from src.data.tokenize import Token, glued_split_points
from src.data.validate import ASPECTS, boundary_inside_word, is_word_char

TAGS = ("O", *(f"{p}-{a}" for a in ASPECTS for p in ("B", "I")))
MAX_SNAP_FRAGMENT = 2


def _word_run(text: str, pos: int) -> tuple[int, int]:
    """Extent of the letter/digit run containing the boundary at `pos`."""
    start, end = pos, pos
    while start > 0 and is_word_char(text[start - 1]):
        start -= 1
    while end < len(text) and is_word_char(text[end]):
        end += 1
    return start, end


def is_glued_boundary(text: str, pos: int) -> bool:
    """True if `pos` is where the glued-word rule splits its run (Q-3a: a lost newline)."""
    start, end = _word_run(text, pos)
    return pos - start in glued_split_points(text[start:end])


def snap_boundaries(text: str, spans: list[list], syllables: frozenset[str], log: list[dict] | None = None,
                    rec_id: str = "") -> tuple[list[list], Counter]:
    """Fix span boundaries that cut a real syllable by 1-2 characters (Q-3b), e.g. "N|hận" -> "|Nhận".

    A boundary inside a letter run is extended to the run's edge only when all hold:
      - it is not a glued-word boundary (those are correct spans, Q-3a),
      - the part left outside the span is <= 2 characters,
      - the whole run is one syllable in VnCoreNLP's vocabulary,
      - the extended span does not overlap its neighbour.
    Offsets are never moved inward. Everything else stays as annotated (forced cuts handle it).
    """
    counts = Counter()
    out = [list(s) for s in spans]
    for i, span in enumerate(out):
        for side in (0, 1):
            pos = span[side]
            if not boundary_inside_word(text, pos):
                continue
            if is_glued_boundary(text, pos):
                counts["kept_glued"] += 1
                continue
            run_start, run_end = _word_run(text, pos)
            run = unicodedata.normalize("NFC", text[run_start:run_end]).lower()
            target = run_start if side == 0 else run_end
            fragment = pos - run_start if side == 0 else run_end - pos
            prev_end = out[i - 1][1] if i > 0 else 0
            next_start = out[i + 1][0] if i + 1 < len(out) else len(text)
            in_bounds = target >= prev_end if side == 0 else target <= next_start
            if fragment <= MAX_SNAP_FRAGMENT and run in syllables and in_bounds:
                counts["snapped"] += 1
                if log is not None:
                    log.append({"id": rec_id, "side": "start" if side == 0 else "end", "from": pos, "to": target,
                                "before": text[span[0]:span[1]],
                                "after": text[target:span[1]] if side == 0 else text[span[0]:target]})
                span[side] = target
            else:
                counts["kept_other"] += 1
    return out, counts


def spans_to_bio(tokens: list[Token], spans: list[list]) -> list[str]:
    """Tag tokens with B-/I-<aspect>. Spans must be sorted, non-overlapping and token-aligned."""
    tags = ["O"] * len(tokens)
    for start, end, label in spans:
        aspect = label.split("#")[0]
        inside = [i for i, t in enumerate(tokens) if t.start >= start and t.end <= end]
        for k, i in enumerate(inside):
            tags[i] = f"{'B' if k == 0 else 'I'}-{aspect}"
    return tags


def repair_bio(tags: list[str]) -> list[str]:
    """Standard repair: an I-X that does not continue a span of aspect X starts a new span (B-X)."""
    out, prev = [], "O"
    for tag in tags:
        if tag.startswith("I-") and prev[2:] != tag[2:]:
            tag = "B-" + tag[2:]
        out.append(tag)
        prev = tag
    return out


def tags_to_word_tags(tags: Sequence[str], words: Sequence[Sequence[int]]) -> list[str]:
    """A word's tag is the tag of its first syllable (gold-mode words never cross a span boundary)."""
    return [tags[word[0]] for word in words]


def word_tags_to_tags(word_tags: Sequence[str], words: Sequence[Sequence[int]], n_tokens: int) -> list[str]:
    """Syllable tags from word tags, BIO-repaired. Words with no tag (truncated comments) stay O.

    A tagged word puts its tag on its first syllable and I- on the rest. Shared by the word-level
    models: PhoBERT (stage 1) and the word-level CRF of ablation E5(b)."""
    tags = ["O"] * n_tokens
    for word, tag in zip(words, word_tags):
        if tag == "O":
            continue
        for k, i in enumerate(word):
            tags[i] = f"{tag[:2] if k == 0 else 'I-'}{tag[2:]}"
    return repair_bio(tags)


def bio_to_spans(tokens: list[Token], tags: list[str]) -> list[tuple[int, int, str]]:
    """Decode (repaired) BIO tags to (start, end, aspect) char offsets in the raw text."""
    spans: list[list] = []
    for token, tag in zip(tokens, repair_bio(tags)):
        if tag.startswith("B-"):
            spans.append([token.start, token.end, tag[2:]])
        elif tag.startswith("I-"):
            spans[-1][1] = token.end
    return [tuple(s) for s in spans]
