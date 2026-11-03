"""Token-level Unicode NFC normalization, applied after BIO tagging (P1, spec §5.3).

Only token texts are normalized; token offsets keep pointing at the raw text (Q-4), even
when NFC changes a token's length.
"""
import unicodedata
from typing import Iterable


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def normalize_tokens(tokens: Iterable) -> list[str]:
    """NFC text of each token. Accepts Token tuples or [text, start, end] lists."""
    return [nfc(tok[0]) for tok in tokens]
