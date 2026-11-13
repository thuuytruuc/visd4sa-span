"""End-to-end inference shared by evaluation and the web demo (spec §5.6).

SYS-ML: inference tokenization (P2, no gold cuts) -> NFC (P1) -> R1 features -> CRF -> BIO repair
-> character spans -> (aspect, NFC span text) -> TF-IDF + LR -> polarity.
SYS-DL: inference tokenization -> NFC -> VnCoreNLP on the whole comment -> PhoBERT tagger -> BIO repair
-> character spans -> (aspect words, segmented span) -> PhoBERT classifier -> polarity.
Models are loaded once per process, or passed in as `models=...` by a caller that owns them. A machine
without Java passes `segmented=`: the precomputed segmentation from data/processed, one source per comment.
"""
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal, Sequence

from src.data.normalize import normalize_tokens
from src.data.to_bio import bio_to_spans
from src.data.tokenize import Token, tokenize
from src.features.crf_features import sent_features
from src.features.tfidf import span_inputs
from src.utils import ROOT

CHECKPOINTS = ROOT / "checkpoints"
CONFIGS = ROOT / "configs"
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


@dataclass(frozen=True)
class DLModels:
    """SYS-DL's trained models: the stage-1 PhoBERT tagger and the stage-2 PhoBERT classifier."""
    tagger: Any  # src.models.phobert_token.PhoBERTTagger
    classifier: Any  # src.models.phobert_seq.PolarityClassifier


def inference_settings(config_name: str, device: str) -> dict:
    """max_length, batch size and fp16 as the stage's config trained with them (fp16 only on the GPU)."""
    import yaml

    config = yaml.safe_load((CONFIGS / config_name).read_text(encoding="utf-8"))
    return {"device": device, "max_length": config["max_length"], "batch_size": config["batch_size"],
            "fp16": bool(config["fp16"]) and device == "cuda"}


def read_dl(seed: int = 42, device: str | None = None) -> DLModels:
    """Read both PhoBERT checkpoints of one seed from disk (uncached). Spec E7 pairs stage-1 seed i with stage-2 seed i."""
    from src.models.phobert_seq import PolarityClassifier
    from src.models.phobert_token import PhoBERTTagger
    from src.utils import get_device

    device = device or get_device()
    paths = CHECKPOINTS / f"phobert_token_seed{seed}", CHECKPOINTS / f"phobert_seq_seed{seed}"
    for path in paths:  # transformers would report a missing folder as a Hub lookup failure
        if not path.is_dir():
            raise FileNotFoundError(path)
    return DLModels(PhoBERTTagger.load(paths[0], **inference_settings("phobert_token.yaml", device)),
                    PolarityClassifier.load(paths[1], **inference_settings("phobert_seq.yaml", device)))


load_dl = lru_cache(maxsize=None)(read_dl)  # process-wide cache, like load_ml


def _models(system: System, models: MLModels | DLModels | None) -> MLModels | DLModels:
    """The models for `system`: the given ones, checked to belong to it, or the process-wide cached ones."""
    kind, load = {"ml": (MLModels, load_ml), "dl": (DLModels, load_dl)}[system]
    if models is None:
        return load()
    if not isinstance(models, kind):
        raise TypeError(f"system {system!r} needs {kind.__name__}, got {type(models).__name__}")
    return models


def segment_text(text: str) -> dict:
    """A raw comment as a source for SYS-DL, the same fields as `infer` in data/processed. Needs VnCoreNLP."""
    from src.data.segment import segment_tokens, word_texts

    tokens = tokenize(text)
    nfc = normalize_tokens(tokens)
    words, forms = segment_tokens(nfc)
    return {"tokens": [list(t) for t in tokens], "nfc": nfc, "words": words, "word_text": word_texts(forms, words)}


def _sources(texts: Sequence[str], segmented: Sequence[dict] | None) -> Sequence[dict]:
    if segmented is None:
        return [segment_text(text) for text in texts]
    if len(segmented) != len(texts):
        raise ValueError(f"{len(texts)} comments but {len(segmented)} segmentations")
    return segmented


def _check_segmented(system: System, segmented: Sequence[dict] | None) -> None:
    if system != "dl" and segmented is not None:
        raise ValueError("only SYS-DL uses a precomputed segmentation")


def predict_spans(texts: Sequence[str], system: System = "ml", models: MLModels | DLModels | None = None,
                  segmented: Sequence[dict] | None = None) -> list[list[tuple[int, int, str]]]:
    """Stage 1: (start, end, aspect) per comment, offsets on the raw text."""
    _check_segmented(system, segmented)
    models = _models(system, models)
    return _dl_spans(_sources(texts, segmented), models) if system == "dl" else _spans(texts, models)


def predict_polarity(texts: Sequence[str], spans: Sequence[Sequence], system: System = "ml",
                     models: MLModels | DLModels | None = None, segmented: Sequence[dict] | None = None) -> list[list[list]]:
    """Stage 2 on given spans (gold for oracle mode, predicted for pipeline mode).
    Returns [[start, end, "ASPECT#POLARITY"], ...] per comment."""
    _check_segmented(system, segmented)
    models = _models(system, models)
    return _dl_polarity(_sources(texts, segmented), spans, models) if system == "dl" else _polarity(texts, spans, models)


def predict_batch(texts: Sequence[str], system: System = "ml", models: MLModels | DLModels | None = None,
                  segmented: Sequence[dict] | None = None) -> list[list[list]]:
    _check_segmented(system, segmented)
    models = _models(system, models)  # resolved once: both stages use the same models
    if system == "dl":
        sources = _sources(texts, segmented)  # segmented once: VnCoreNLP is the slow step
        return _dl_polarity(sources, _dl_spans(sources, models), models)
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


def _dl_spans(sources: Sequence[dict], models: DLModels) -> list[list[tuple[int, int, str]]]:
    tags = models.tagger.predict_records(sources, "gold")  # "gold" means: read the words of these sources as given
    return [bio_to_spans([Token(*t) for t in src["tokens"]], doc) for src, doc in zip(sources, tags)]


def _dl_polarity(sources: Sequence[dict], spans: Sequence[Sequence], models: DLModels) -> list[list[list]]:
    from src.models.phobert_seq import pair_inputs

    flat = [pair for src, doc in zip(sources, spans) for pair in pair_inputs(src, doc)]
    polarities = iter(models.classifier.predict(flat))
    return [[[s, e, f"{label.split('#')[0]}#{next(polarities)}"] for s, e, label in doc] for doc in spans]


def predict(text: str, system: System = "ml", models: MLModels | DLModels | None = None) -> list[list]:
    """Return spans in dataset format: [[start, end, "ASPECT#POLARITY"], ...]."""
    return predict_batch([text], system, models)[0]
