"""Majority baseline and Logistic Regression stage-2 classifier (M2, spec §5.5).

Both are scikit-learn pipelines over (aspect, span text) pairs that predict a polarity.
"""
from pathlib import Path

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features.tfidf import make_features
from src.utils import atomic_write


def make_majority() -> Pipeline:
    """Always the most frequent training polarity (POSITIVE); a lower bound, not a model (spec §4.3)."""
    return Pipeline([("features", make_features()), ("clf", DummyClassifier(strategy="most_frequent"))])


MAX_ITER = 5000


def make_lr_classifier(C: float = 1.0, class_weight: str | None = None, seed: int = 42) -> LogisticRegression:
    return LogisticRegression(C=C, class_weight=class_weight, max_iter=MAX_ITER, random_state=seed)


def make_lr(C: float = 1.0, class_weight: str | None = None, seed: int = 42) -> Pipeline:
    return Pipeline([("features", make_features()), ("clf", make_lr_classifier(C, class_weight, seed))])


def save(model: Pipeline, path: str | Path) -> None:
    """Atomic (see atomic_write): the running demo never loads a half-written checkpoint."""
    with atomic_write(path, binary=True) as f:
        joblib.dump(model, f)


def load(path: str | Path) -> Pipeline:
    return joblib.load(path)
