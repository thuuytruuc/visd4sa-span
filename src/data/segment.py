"""Vietnamese word segmentation with VnCoreNLP RDRSegmenter, per segment between span cut points (P4, spec §5.3).

Words are built on top of the P2 tokens: the NFC token texts of one chunk are joined with spaces,
segmented, and every output word is aligned back to whole tokens. A word is a list of token
indices, so labels and offsets always come from the tokens.

Training/evaluation: chunks end at gold span boundaries, so no word crosses a span edge.
Inference: the whole comment is one chunk.
"""
import os
import platform
import subprocess
from collections import Counter
from functools import lru_cache
from pathlib import Path
import unicodedata
from typing import Callable, Iterable, Sequence

VNCORENLP_DIR = Path(__file__).resolve().parents[2] / "vncorenlp"
JAR_NAME = "VnCoreNLP-1.2.jar"


def ensure_java_home() -> None:
    """On macOS, default JAVA_HOME to JDK 21 when it is unset."""
    if os.environ.get("JAVA_HOME") or platform.system() != "Darwin":
        return
    try:
        home = subprocess.check_output(["/usr/libexec/java_home", "-v", "21"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return
    os.environ["JAVA_HOME"] = home


def vncorenlp_available() -> bool:
    return (VNCORENLP_DIR / JAR_NAME).exists() and (VNCORENLP_DIR / "models" / "wordsegmenter").is_dir()


@lru_cache(maxsize=1)
def get_vncorenlp(max_heap_size: str = "-Xmx2g"):
    """Load VnCoreNLP once per process (the JVM can only start once).

    py_vncorenlp chdirs into its model folder and never changes back, so restore cwd.
    """
    if not vncorenlp_available():
        raise FileNotFoundError(f"VnCoreNLP not found in {VNCORENLP_DIR}; run scripts/setup_vncorenlp.py")
    ensure_java_home()
    import py_vncorenlp

    cwd = os.getcwd()
    try:
        return py_vncorenlp.VnCoreNLP(
            max_heap_size=max_heap_size, annotators=["wseg"], save_dir=str(VNCORENLP_DIR)
        )
    finally:
        os.chdir(cwd)


def load_syllables(path: Path = VNCORENLP_DIR / "models" / "wordsegmenter" / "vi-vocab") -> frozenset[str]:
    """Lowercased NFC syllables from VnCoreNLP's word vocabulary (a serialized java.util.HashSet).

    Used by P3 to decide whether a letter run cut by a span boundary is one real syllable.
    Reads the serialized strings directly (TC_STRING: 0x74 + uint16 length + UTF-8), no JVM needed.
    """
    import struct
    import unicodedata

    data = Path(path).read_bytes()
    words, i = [], 0
    while (j := data.find(b"\x74", i)) >= 0 and j + 3 <= len(data):
        n = struct.unpack(">H", data[j + 1:j + 3])[0]
        try:
            word = data[j + 3:j + 3 + n].decode("utf-8")
        except UnicodeDecodeError:
            i = j + 1
            continue
        if n and word.strip() == word and "\x00" not in word:
            words.append(word)
            i = j + 3 + n
        else:
            i = j + 1
    return frozenset(unicodedata.normalize("NFC", s).lower() for w in words for s in w.split())


def _vncorenlp_words(text: str) -> list[str]:
    return [w for sent in get_vncorenlp().word_segment(text) for w in sent.split(" ") if w]


def _underthesea_words(text: str) -> list[str]:
    from underthesea import word_tokenize

    return [w.replace(" ", "_") for w in word_tokenize(text) if w.strip()]


SEGMENTERS: dict[str, Callable[[str], list[str]]] = {
    "vncorenlp": _vncorenlp_words,
    "underthesea": _underthesea_words,
}


def _pieces(word: str) -> list[str]:
    """Syllables of a segmented word; a word made only of underscores is a literal token."""
    if not word.strip("_"):
        return [word]
    return [p for p in word.split("_") if p]


def _marks_key(text: str) -> tuple[str, list[str]]:
    d = unicodedata.normalize("NFD", text)
    return "".join(c for c in d if not unicodedata.combining(c)), sorted(c for c in d if unicodedata.combining(c))


def _same(piece: str, token: str) -> bool:
    """Whether segmenter output `piece` spells `token`. Two rewrites are tolerated:

    - VnCoreNLP moves tone marks to the new-style position ("khóa" -> "khoá", "tùy" -> "tuỳ");
    - pyjnius corrupts characters outside the BMP ("😍" -> U+F60D).
    """
    if piece == token:
        return True
    if len(piece) == len(token) and all(a == b or ord(b) > 0xFFFF for a, b in zip(piece, token)):
        return True
    return _marks_key(piece) == _marks_key(token)


def align_words(tokens: Sequence[str], words: Sequence[str]) -> tuple[list[int], list[str], int] | None:
    """Match segmenter output to tokens, or None if it cannot be matched.

    Returns the word id of every token, the segmenter's spelling of every token (tone-mark
    rewrites kept, corrupted non-BMP characters replaced by the token's own), and the number of
    tokens the segmenter split over two words. Pieces (`_`-separated syllables) are consumed
    until they spell the next token; a split token stays in the word of its first piece.
    """
    pieces = [(p, w) for w, word in enumerate(words) for p in _pieces(word)]
    word_of, forms, i, split = [], [], 0, 0
    for token in tokens:
        if i >= len(pieces):
            return None
        acc, first = "", pieces[i][1]
        while len(acc) < len(token) and i < len(pieces):
            acc += pieces[i][0]
            split += pieces[i][1] != first
            i += 1
        if not _same(acc, token):
            return None
        word_of.append(first)
        forms.append(token if acc == token or any(ord(c) > 0xFFFF for c in token) else acc)
    if i != len(pieces):
        return None
    return word_of, forms, split


def chunk_starts(token_offsets: Sequence[Sequence[int]], cut_points: Iterable[int]) -> list[int]:
    """Indices of tokens that open a new chunk: the first token, every token that starts at a cut,
    and every token after one that ends at a cut (a span end is usually followed by a space).

    `token_offsets` holds (start, end) per token, e.g. the [text, start, end] tokens sliced [1:].
    """
    cuts = set(cut_points)
    return [
        i for i, (start, _) in enumerate(token_offsets)
        if i == 0 or start in cuts or token_offsets[i - 1][1] in cuts
    ]


def segment_tokens(
    tokens: Sequence[str],
    starts: Sequence[int] = (0,),
    segmenter: str = "vncorenlp",
    stats: Counter | None = None,
) -> tuple[list[list[int]], list[str]]:
    """Group tokens into words, segmenting each chunk [starts[k], starts[k+1]) on its own.

    Returns the words (token indices) and the segmenter's spelling of every token. A chunk whose
    output cannot be aligned falls back to one word per token with the tokens' own spelling
    (counted in `stats["fallback_chunks"]`).
    """
    stats = stats if stats is not None else Counter()
    segment = SEGMENTERS[segmenter]
    bounds = [*sorted(set(starts) | {0}), len(tokens)] if tokens else []
    words: list[list[int]] = []
    forms: list[str] = []
    for a, b in zip(bounds, bounds[1:]):
        chunk = list(tokens[a:b])
        stats["chunks"] += 1
        aligned = align_words(chunk, segment(" ".join(chunk)))
        if aligned is None:
            stats["fallback_chunks"] += 1
            words.extend([a + i] for i in range(len(chunk)))
            forms.extend(chunk)
            continue
        word_of, chunk_forms, split = aligned
        stats["split_tokens"] += split
        stats["respelled_tokens"] += sum(f != t for f, t in zip(chunk_forms, chunk))
        forms.extend(chunk_forms)
        for i, w in enumerate(word_of):
            if i and w == word_of[i - 1]:
                words[-1].append(a + i)
            else:
                words.append([a + i])
    stats["words"] += len(words)
    return words, forms


def word_texts(forms: Sequence[str], words: Sequence[Sequence[int]]) -> list[str]:
    """PhoBERT input form: the segmenter's spelling of a word's syllables joined with `_` ("kiểu_dáng")."""
    return ["_".join(forms[i] for i in word) for word in words]
