"""TF-IDF syllable 1-2 gram + char 2-5 gram features (R2, spec §5.4).

Input of stage 2 is one (aspect, span text) pair per span; the span text is the NFC form of the
raw text slice (P1). Features: TF-IDF of lowercase syllable 1-2 grams (P2 tokenizer), TF-IDF of
character 2-5 grams inside word boundaries (`char_wb`), and a one-hot of the aspect.
All three are fit on train only.
"""
from typing import Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from src.data.normalize import nfc
from src.data.tokenize import tokenize


def span_inputs(text: str, spans: Sequence[Sequence]) -> list[tuple[str, str]]:
    """(aspect, NFC span text) for each span; labels may be "ASPECT" or "ASPECT#POLARITY"."""
    return [(label.split("#")[0], nfc(text[s:e])) for s, e, label in spans]


def syllables(text: str) -> list[str]:
    return [t.text for t in tokenize(text)]


def _texts(X):
    return [text for _, text in X]


def _aspects(X):
    return [[aspect] for aspect, _ in X]


def make_features() -> FeatureUnion:
    return FeatureUnion([
        ("syllable", Pipeline([
            ("select", FunctionTransformer(_texts)),
            ("tfidf", TfidfVectorizer(
                tokenizer=syllables, token_pattern=None, lowercase=True, ngram_range=(1, 2), sublinear_tf=True,
            )),
        ])),
        ("char", Pipeline([
            ("select", FunctionTransformer(_texts)),
            ("tfidf", TfidfVectorizer(
                analyzer="char_wb", lowercase=True, ngram_range=(2, 5), min_df=2, sublinear_tf=True,
            )),
        ])),
        ("aspect", Pipeline([
            ("select", FunctionTransformer(_aspects)),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])),
    ])
