"""Majority baseline and Logistic Regression stage-2 classifier (M2, spec §5.5).

Both are scikit-learn pipelines over (aspect, span text) pairs that predict a polarity.
"""
from pathlib import Path

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features.tfidf import make_features


def make_majority() -> Pipeline:
    """Always the most frequent training polarity (POSITIVE); a lower bound, not a model (spec §4.3)."""
    return Pipeline([("features", make_features()), ("clf", DummyClassifier(strategy="most_frequent"))])


def make_lr(C: float = 1.0, class_weight: str | None = None, seed: int = 42) -> Pipeline:
    return Pipeline([
        ("features", make_features()),
        ("clf", LogisticRegression(C=C, class_weight=class_weight, max_iter=5000, random_state=seed)),
    ])


def save(model: Pipeline, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load(path: str | Path) -> Pipeline:
    return joblib.load(path)
