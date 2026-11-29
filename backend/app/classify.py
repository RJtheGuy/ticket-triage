"""Step 2 – category: a classifier trained on top of the encoder's vectors.

The encoder stays frozen; only a small classifier is trained (a "linear probe").
That works with tens of examples per category and trains in milliseconds, so
retraining after new labels is cheap. Choose the classifier in models.yaml.
"""
from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC


class CentroidClassifier:
    """One average vector per category; probabilities from a softmax over cosine scores."""

    def __init__(self, temperature: float = 10.0):
        self.temperature = temperature

    def fit(self, X: np.ndarray, y: list[str]):
        self.classes_ = np.array(sorted(set(y)))
        y = np.asarray(y)
        centroids = np.stack([X[y == c].mean(axis=0) for c in self.classes_])
        self._centroids = centroids / np.linalg.norm(centroids, axis=1, keepdims=True)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self.temperature * (X @ self._centroids.T)
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def make_classifier(kind: str):
    if kind == "logreg":      # strong default: linear, probabilities, fast
        return LogisticRegression(max_iter=2000, C=10.0)
    if kind == "linear_svc":  # often slightly sharper; calibrated to get probabilities
        return CalibratedClassifierCV(LinearSVC(C=1.0), cv=3)
    if kind == "knn":         # no training at all: votes of the 5 most similar examples
        return KNeighborsClassifier(n_neighbors=5, weights="distance", metric="cosine")
    if kind == "centroid":    # simplest possible baseline
        return CentroidClassifier()
    raise ValueError(f"unknown classifier {kind!r}")


class CategoryModel:
    def __init__(self, kind: str, review_below: float):
        self.kind = kind
        self.review_below = review_below
        self.model = make_classifier(kind)

    def fit(self, X: np.ndarray, y: list[str]) -> "CategoryModel":
        self.model.fit(X, y)
        return self

    @property
    def categories(self) -> list[str]:
        return [str(c) for c in self.model.classes_]

    def predict(self, vector: np.ndarray) -> dict:
        probs = self.model.predict_proba(vector.reshape(1, -1))[0]
        order = np.argsort(probs)[::-1]
        confidence = float(probs[order[0]])
        return {
            "categoria": str(self.model.classes_[order[0]]),
            "confidenza": round(confidence, 2),
            "alternativa": str(self.model.classes_[order[1]]) if len(order) > 1 else None,
            "da_verificare": confidence < self.review_below,
        }

    def macro_f1(self, X: np.ndarray, y: list[str]) -> float:
        return float(f1_score(y, self.model.predict(X), average="macro", zero_division=0))
