"""Regex tokenization on raw text with forced cuts at span boundaries and glued-word splitting (P2, spec §5.2).

Tokens are runs of letters/combining marks/digits, or a single grapheme cluster of anything
else (punctuation, emoji incl. ZWJ sequences and skin tones). Whitespace is never a token.
Offsets are code-point offsets into the raw text.

Forced cuts use gold span boundaries, so pass `cut_points` only when building training
labels or gold spans; inference uses the regex and glued-word rules alone.
"""
import unicodedata
from typing import Iterable, NamedTuple

import regex

TOKEN_RE = regex.compile(r"(?P<space>\s+)|(?P<word>[\p{L}\p{M}\p{N}]+)|(?P<other>\X)")

# Camel-case words that are not two glued words. Matched case-sensitively inside a letter run.
PROTECTED_WORDS = (
    "iPhone", "iPad", "iOS", "iCloud", "iMac", "YouTube", "WiFi", "mAh",
    "SamSung", "ViVo", "MiUi", "TikTok", "PlayStore", "AppStore",
)


class Token(NamedTuple):
    text: str
    start: int
    end: int


def _is_mark(ch: str) -> bool:
    return unicodedata.category(ch).startswith("M")


def _base_before(run: str, k: int) -> str:
    """Nearest non-mark character before position k (marks belong to the letter before them)."""
    for i in range(k - 1, -1, -1):
        if not _is_mark(run[i]):
            return run[i]
    return ""


def _base_after(run: str, k: int) -> str:
    """Nearest non-mark character after position k."""
    for ch in run[k + 1:]:
        if not _is_mark(ch):
            return ch
    return ""


def _upper_run_before(run: str, k: int) -> int:
    """Number of uppercase letters immediately before position k (ignoring marks)."""
    n = 0
    for i in range(k - 1, -1, -1):
        if _is_mark(run[i]):
            continue
        if not run[i].isupper():
            break
        n += 1
    return n


def glued_split_points(run: str) -> list[int]:
    """Offsets inside a letter/digit run where two words were glued together (lost newline).

    - lower -> Upper+lower: "tốtPin" -> "tốt|Pin" (needs >=2 letters on the left and a lowercase
      letter after the capital, so typos like "đIện" and "tôI" are not split)
    - UPPER(>=2) -> Upper+lower: "OKPin" -> "OK|Pin"
    Positions inside a protected word (iPhone, mAh, ...) are never split.
    """
    protected = set()
    for word in PROTECTED_WORDS:
        for m in regex.finditer(regex.escape(word), run):
            protected.update(range(m.start() + 1, m.end()))
    points = []
    for k in range(1, len(run)):
        ch = run[k]
        if not ch.isupper() or k in protected or not _base_after(run, k).islower():
            continue
        prev = _base_before(run, k)
        left_len = sum(not _is_mark(c) for c in run[:k])
        if (prev.islower() and left_len >= 2) or (prev.isupper() and _upper_run_before(run, k) >= 2):
            points.append(k)
    return points


def tokenize(text: str, cut_points: Iterable[int] = (), split_glued: bool = True) -> list[Token]:
    """Tokenize raw text. `split_glued=False` turns off glued-word splitting (ablation E5(a))."""
    cuts = sorted(set(cut_points))
    tokens: list[Token] = []
    for m in TOKEN_RE.finditer(text):
        if m.lastgroup == "space":
            continue
        start, end = m.span()
        inner = glued_split_points(m.group()) if (m.lastgroup == "word" and split_glued) else []
        bounds = {start + k for k in inner}
        bounds.update(c for c in cuts if start < c < end)
        edges = [start, *sorted(bounds), end]
        tokens.extend(Token(text[a:b], a, b) for a, b in zip(edges, edges[1:]))
    return tokens
