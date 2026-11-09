"""End-to-end inference shared by evaluation and the web demo (spec §5.6).

SYS-ML: inference tokenization (P2, no gold cuts) -> NFC (P1) -> R1 features -> CRF -> BIO repair
-> character spans -> (aspect, NFC span text) -> TF-IDF + LR -> polarity.
Models are loaded once per process, or passed in as `models=MLModels(...)` by a caller that owns them.
"""
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal, Sequence

from src.data.normalize import normalize_tokens
from src.data.to_bio import bio_to_spans
from src.data.tokenize import tokenize
from src.features.crf_features import sent_features
from src.features.tfidf import span_inputs
from src.utils import ROOT

CHECKPOINTS = ROOT / "checkpoints"
System = Literal["ml", "dl"]


@dataclass(frozen=True)
class MLModels:
    """SYS-ML's trained models: the stage-1 CRF tagger and the stage-2 TF-IDF + LR pipeline."""
    crf: Any  # src.models.crf.CRFTagger (imported lazily: training deps stay out of import time)
    lr: Any  # sklearn Pipeline


def read_ml(crf_path: str = str(CHECKPOINTS / "crf.crfsuite"),
            lr_path: str = str(CHECKPOINTS / "lr.joblib")) -> MLModels:
    """Read the CRF and LR checkpoints from disk (uncached)."""
    from src.models import linear
    from src.models.crf import CRFTagger

    return MLModels(CRFTagger.load(crf_path), linear.load(lr_path))


# Process-wide cache for scripts and tests. The web demo caches read_ml() itself and passes `models`.
load_ml = lru_cache(maxsize=None)(read_ml)


def _ml_models(system: System, models: MLModels | None) -> MLModels:
    """The models for `system`: the given ones, checked to belong to it, or the process-wide cached ones."""
    if system != "ml":
        raise NotImplementedError("SYS-DL is Phases 6-7")
    if models is None:
        return load_ml()
    if not isinstance(models, MLModels):
        raise TypeError(f"system 'ml' needs MLModels, got {type(models).__name__}")
    return models


def predict_spans(texts: Sequence[str], system: System = "ml",
                  models: MLModels | None = None) -> list[list[tuple[int, int, str]]]:
    """Stage 1: (start, end, aspect) per comment, offsets on the raw text."""
    return _spans(texts, _ml_models(system, models))


def predict_polarity(texts: Sequence[str], spans: Sequence[Sequence], system: System = "ml",
                     models: MLModels | None = None) -> list[list[list]]:
    """Stage 2 on given spans (gold for oracle mode, predicted for pipeline mode).
    Returns [[start, end, "ASPECT#POLARITY"], ...] per comment."""
    return _polarity(texts, spans, _ml_models(system, models))


def predict_batch(texts: Sequence[str], system: System = "ml", models: MLModels | None = None) -> list[list[list]]:
    models = _ml_models(system, models)  # resolved once: both stages use the same models
    return _polarity(texts, _spans(texts, models), models)


def _spans(texts: Sequence[str], models: MLModels) -> list[list[tuple[int, int, str]]]:
    tokens = [tokenize(text) for text in texts]
    feats = [sent_features(normalize_tokens(toks), [(t.start, t.end) for t in toks]) for toks in tokens]
    return [bio_to_spans(toks, tags) for toks, tags in zip(tokens, models.crf.predict(feats))]


def _polarity(texts: Sequence[str], spans: Sequence[Sequence], models: MLModels) -> list[list[list]]:
    inputs = [span_inputs(text, doc) for text, doc in zip(texts, spans)]
    flat = [x for doc in inputs for x in doc]
    polarities = iter(models.lr.predict(flat) if flat else [])
    return [
        [[s, e, f"{label.split('#')[0]}#{next(polarities)}"] for s, e, label in doc]
        for doc in spans
    ]


def predict(text: str, system: System = "ml", models: MLModels | None = None) -> list[list]:
    """Return spans in dataset format: [[start, end, "ASPECT#POLARITY"], ...]."""
    return predict_batch([text], system, models)[0]
