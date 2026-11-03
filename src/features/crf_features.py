"""Hand-crafted token features for the CRF (R1, spec §5.4).

Features of token i: lowercase form, shape, case/digit/punctuation flags, 1-3 character
prefixes and suffixes, whether it is glued to the previous token (no whitespace in between:
a lost newline, Q-3a), the lowercase form and shape of tokens i-2..i+2, token bigrams, and
BOS/EOS markers. Tokens are the NFC token texts (P1); offsets are only used for the glued flag.
"""
from typing import Sequence

import regex

LETTER_OR_DIGIT = regex.compile(r"[\p{L}\p{N}]")
SHAPE_REPEATS = regex.compile(r"(.)\1+")


def shape(token: str) -> str:
    """Collapsed word shape: "Pin" -> "Xx", "iPhone12" -> "xXxd", "..." -> "."."""
    out = []
    for ch in token:
        if ch.isupper():
            out.append("X")
        elif ch.isalpha():
            out.append("x")
        elif ch.isdigit():
            out.append("d")
        elif regex.match(r"\p{M}", ch):
            continue
        else:
            out.append(ch)
    return SHAPE_REPEATS.sub(r"\1", "".join(out))


def token_features(token: str) -> dict:
    low = token.lower()
    return {
        "low": low,
        "shape": shape(token),
        "is_upper": token.isupper(),
        "is_title": token.istitle(),
        "is_digit": token.isdigit(),
        "is_punct": not LETTER_OR_DIGIT.search(token),
        **{f"pre{k}": low[:k] for k in (1, 2, 3) if len(low) >= k},
        **{f"suf{k}": low[-k:] for k in (1, 2, 3) if len(low) >= k},
    }


def sent_features(tokens: Sequence[str], offsets: Sequence[Sequence[int]] | None = None, window: int = 2) -> list[dict]:
    """Feature dicts for one comment. `offsets` holds (start, end) per token, for the glued flag."""
    n = len(tokens)
    lows = [t.lower() for t in tokens]
    shapes = [shape(t) for t in tokens]
    feats = []
    for i, token in enumerate(tokens):
        f = {"bias": 1.0, **token_features(token)}
        if offsets is not None and i > 0:
            f["glued"] = offsets[i][0] == offsets[i - 1][1]
        for d in range(-window, window + 1):
            if d == 0:
                continue
            j = i + d
            if 0 <= j < n:
                f[f"{d:+d}:low"] = lows[j]
                f[f"{d:+d}:shape"] = shapes[j]
            elif j == -1:
                f["BOS"] = True
            elif j == n:
                f["EOS"] = True
        if i > 0:
            f["-1:bigram"] = f"{lows[i - 1]}|{lows[i]}"
        if i < n - 1:
            f["+1:bigram"] = f"{lows[i]}|{lows[i + 1]}"
        feats.append(f)
    return feats
