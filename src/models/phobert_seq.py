"""PhoBERT sequence classification for stage 2 (M4, spec §5.5).

The input is a text pair: the aspect as Vietnamese words PhoBERT knows, then the span as segmented words,
encoded by the tokenizer as `<s> aspect </s></s> span </s>`. The span comes from a "source": a record, or
its `infer` part, holding `tokens`, `nfc`, `words` and `word_text`. Gold spans use the gold-mode source, whose
words never cross a span edge; predicted spans use the inference-mode source, with no gold information.
"""
from pathlib import Path
from typing import Callable, ClassVar, Sequence

from transformers import AutoModelForSequenceClassification, DataCollatorWithPadding

from src.data.validate import POLARITIES
from src.models.phobert_token import EpochResult, PhoBERTModel, train_epochs

LABEL2ID = {polarity: i for i, polarity in enumerate(POLARITIES)}
ID2LABEL = {i: polarity for polarity, i in LABEL2ID.items()}
ASPECT_WORDS = {
    "BATTERY": "pin", "CAMERA": "camera", "DESIGN": "thiết_kế", "FEATURES": "tính_năng", "GENERAL": "chung",
    "PERFORMANCE": "hiệu_năng", "PRICE": "giá", "SCREEN": "màn_hình", "SER&ACC": "dịch_vụ phụ_kiện", "STORAGE": "bộ_nhớ",
}


def span_text(source: dict, start: int, end: int) -> str:
    """The segmented words of the character span. A word only partly inside keeps just its syllables inside."""
    tokens = source["tokens"]
    parts = []
    for word, text in zip(source["words"], source["word_text"]):
        inside = [i for i in word if tokens[i][1] < end and tokens[i][2] > start]
        if len(inside) == len(word):
            parts.append(text)
        elif inside:
            parts.append("_".join(source["nfc"][i] for i in inside))
    return " ".join(parts)


def pair_inputs(source: dict, spans: Sequence[Sequence]) -> list[tuple[str, str]]:
    """(aspect words, segmented span) per span; labels may be "ASPECT" or "ASPECT#POLARITY"."""
    return [(ASPECT_WORDS[label.split("#")[0]], span_text(source, s, e)) for s, e, label in spans]


def encode_pair(tokenizer, aspect: str, span: str, max_length: int) -> tuple[list[int], bool]:
    """Input ids for one pair and whether the span had to be cut to fit max_length."""
    ids = tokenizer(aspect, span)["input_ids"]
    if len(ids) <= max_length:
        return ids, False
    return tokenizer(aspect, span, truncation="only_second", max_length=max_length)["input_ids"], True


class PolarityClassifier(PhoBERTModel):
    auto_model: ClassVar = AutoModelForSequenceClassification

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[str]:
        """The polarity of each (aspect words, segmented span) pair."""
        encoded = [encode_pair(self.tokenizer, aspect, span, self.max_length)[0] for aspect, span in pairs]
        out: list[str] = [""] * len(pairs)
        id2label = self.model.config.id2label  # the checkpoint's own mapping, whatever POLARITIES has become since
        for batch, ids in self.predict_ids(encoded):
            for class_id, i in zip(ids, batch):
                out[i] = id2label[class_id]
        return out


def fit(classifier: PolarityClassifier, pairs: Sequence[tuple[str, str]], labels: Sequence[str], config: dict, seed: int,
        out_dir: str | Path, evaluate: Callable[[PolarityClassifier], dict]) -> dict:
    """Train stage 2 and keep the epoch with the best dev macro-F1 in `out_dir`.

    `evaluate` returns polarity_scores on gold dev spans.
    """
    encoded = [encode_pair(classifier.tokenizer, aspect, span, classifier.max_length) for aspect, span in pairs]
    features = [{"input_ids": ids, "attention_mask": [1] * len(ids), "labels": LABEL2ID[label]}
                for (ids, _), label in zip(encoded, labels)]

    def report(model: PolarityClassifier) -> EpochResult:
        s = evaluate(model)
        neutral = s["per_class"]["NEUTRAL"]
        return EpochResult(s["macro_f1"], {
            "accuracy": s["accuracy"], "macro_f1": s["macro_f1"], "neutral_recall": neutral["recall"], "neutral_f1": neutral["f1"],
        }, f"dev accuracy {s['accuracy']:.4f} macro-F1 {s['macro_f1']:.4f} NEUTRAL recall {neutral['recall']:.4f}")

    result = train_epochs(classifier, features, DataCollatorWithPadding(classifier.tokenizer), config, seed, out_dir, report)
    return {"history": result["history"], "best_epoch": result["best_epoch"], "best_macro_f1": result["best_score"],
            "train_truncated": sum(truncated for _, truncated in encoded), "train_spans": len(encoded)}
