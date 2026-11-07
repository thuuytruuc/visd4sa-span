"""CRF stage-1 tagger via sklearn-crfsuite (M1, spec §5.5).

L-BFGS with L1 (c1) and L2 (c2) regularization over the 21 stage-1 tags, at token (syllable) level.
"""
import threading
from pathlib import Path
from typing import Sequence

import sklearn_crfsuite

from src.data.to_bio import repair_bio
from src.features.crf_features import sent_features


def featurize(records: Sequence[dict], mode: str = "gold") -> list[list[dict]]:
    """Features for processed records (data/processed). `mode` "gold" uses the gold-cut tokens
    (training labels), "infer" the inference-mode tokens (no gold cuts)."""
    out = []
    for rec in records:
        src = rec if mode == "gold" else rec["infer"]
        out.append(sent_features(src["nfc"], [t[1:] for t in src["tokens"]]))
    return out


class CRFTagger:
    """Thread-safe: predict() may be called from several threads (the web demo shares one tagger across
    sessions), although the underlying pycrfsuite Tagger is not."""

    def __new__(cls, *args, **kwargs):
        # Every instance gets its lock here: through __init__, load() and unpickling (which skip __init__).
        tagger = super().__new__(cls)
        tagger._lock = threading.Lock()
        return tagger

    def __init__(self, c1: float = 0.1, c2: float = 0.1, max_iter: int = 200, model_path: str | Path | None = None):
        self.params = {"c1": c1, "c2": c2, "max_iter": max_iter}
        self.model_path = str(model_path) if model_path else None
        self.crf = sklearn_crfsuite.CRF(
            algorithm="lbfgs", c1=c1, c2=c2, max_iterations=max_iter,
            all_possible_transitions=True, model_filename=self.model_path,
        )

    def fit(self, X: list[list[dict]], y: list[list[str]]) -> "CRFTagger":
        if self.model_path:
            Path(self.model_path).parent.mkdir(parents=True, exist_ok=True)
        self.crf.fit(X, y)
        return self

    def __getstate__(self) -> dict:
        """Picklable (process pools, copy.deepcopy): the lock is left out; unpickling gets a new one from __new__."""
        state = self.__dict__.copy()
        del state["_lock"]
        return state

    def __copy__(self) -> "CRFTagger":
        """A shallow copy shares the pycrfsuite Tagger, so it shares the lock too (copy.deepcopy gets its own)."""
        copy = type(self).__new__(type(self))
        copy.__dict__.update(self.__dict__)
        return copy

    def predict(self, X: list[list[dict]]) -> list[list[str]]:
        """Predicted tags, BIO-repaired (an I-X not continuing X becomes B-X)."""
        with self._lock:
            tags = self.crf.predict(X)
        return [repair_bio(list(t)) for t in tags]

    @classmethod
    def load(cls, model_path: str | Path) -> "CRFTagger":
        """Load a model written by fit() with `model_path` set.

        The model file is opened here, not on the first predict(): a corrupt file fails at load time
        and load time includes the read.
        """
        if not Path(model_path).exists():
            raise FileNotFoundError(model_path)
        tagger = cls.__new__(cls)
        tagger.params, tagger.model_path = {}, str(model_path)
        tagger.crf = sklearn_crfsuite.CRF(model_filename=str(model_path))
        # sklearn-crfsuite opens the pycrfsuite Tagger lazily, on first access; force it now.
        # pycrfsuite raises ValueError on an unreadable file; None would mean nothing was opened.
        if tagger.crf.tagger_ is None:
            raise RuntimeError(f"sklearn-crfsuite did not open {model_path}")
        return tagger
