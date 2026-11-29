"""Step 4 – possible duplicates: score a ticket against every active known issue.

score = similarity (cosine, BM25 or a weighted mix of the two)
        + bonus for hard signals both share (same error code, same system)

Cosine on embeddings catches paraphrases; BM25 catches exact rare words (codes,
product names); the signal bonus catches terse log lines. Every part of the
score is returned, so the UI can explain each flag. Choose the method in models.yaml.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .text import tokens


class BM25:
    """Okapi BM25, normalised to 0-1 by the best score the query could reach."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs: list[Counter] = []

    def fit(self, texts: list[str]) -> "BM25":
        self.docs = [Counter(tokens(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.docs else 1.0
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        return self

    def scores(self, query: str) -> np.ndarray:
        terms = [t for t in set(tokens(query)) if t in self.idf]
        best_possible = sum(self.idf[t] * (self.k1 + 1) for t in terms) or 1.0
        out = []
        for doc, length in zip(self.docs, self.lengths):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_len)
            s = sum(self.idf[t] * doc[t] * (self.k1 + 1) / (doc[t] + norm) for t in terms if t in doc)
            out.append(s / best_possible)
        return np.array(out)


class DuplicateIndex:
    def __init__(self, encoder, extract, cfg: dict):
        self.encoder = encoder
        self.extract = extract            # the extraction function of step 1
        self.method = cfg["method"]
        self.weight = cfg.get("semantic_weight", 0.7)
        self.bonus = cfg.get("signal_bonus", {})
        self.issues: list[dict] = []
        self.vectors = np.zeros((0, 1))
        self.signals: list[dict] = []
        self.bm25 = BM25()

    @staticmethod
    def issue_text(issue: dict) -> str:
        return f'{issue["title"]}. {issue["description"]}'

    def build(self, issues: list[dict]) -> "DuplicateIndex":
        self.issues = list(issues)
        texts = [self.issue_text(i) for i in self.issues]
        self.vectors = self.encoder.encode(texts) if texts else np.zeros((0, 1))
        self.signals = [self.extract(t) for t in texts]
        self.bm25.fit(texts)
        return self

    def rank(self, text: str, details: dict, vector: np.ndarray) -> list[dict]:
        """Every issue with its score and the parts that make it up, best first."""
        if not self.issues:
            return []
        cosine = self.vectors @ vector
        keyword = self.bm25.scores(text)
        if self.method == "cosine":
            base = cosine
        elif self.method == "bm25":
            base = keyword
        else:
            base = self.weight * cosine + (1 - self.weight) * keyword
        ranked = []
        for issue, b, c, k, sig in zip(self.issues, base, cosine, keyword, self.signals):
            shared, bonus = [], 0.0
            for field, weight in self.bonus.items():
                common = sorted(set(details.get(field, [])) & set(sig.get(field, [])))
                if common:
                    shared += common
                    bonus += weight
            ranked.append({"id": issue["id"], "titolo": issue["title"],
                           "somiglianza": round(min(1.0, float(b) + bonus), 3),
                           "coseno": round(float(c), 3), "bm25": round(float(k), 3),
                           "bonus": round(bonus, 2), "segnali_comuni": shared})
        return sorted(ranked, key=lambda r: r["somiglianza"], reverse=True)

    def check(self, text: str, details: dict, vector: np.ndarray, threshold: float) -> dict:
        ranked = self.rank(text, details, vector)
        best = ranked[0] if ranked else None
        is_duplicate = bool(best and best["somiglianza"] >= threshold)
        issue = next((i for i in self.issues if best and i["id"] == best["id"]), None)
        return {
            "possibile_duplicato": is_duplicate,
            "soglia": round(threshold, 3),
            "metodo": self.method,
            "problema": {**issue, **best} if is_duplicate else None,
            "piu_simili": ranked[:3],
        }


def best_threshold(scores: list[float], top_correct: list[bool], is_dup: list[bool],
                   beta: float = 1.0) -> tuple[float, float]:
    """Threshold with the best F-beta on labelled tickets; the middle of the best plateau.

    beta > 1 favours recall (a missed duplicate costs more than a wrong flag a
    human dismisses); beta = 1 is the plain F1.

    scores:      best duplicate score of each labelled ticket
    top_correct: the best candidate is the right known issue
    is_dup:      the ticket really is a duplicate of some known issue
    """
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    f1s = []
    for t in grid:
        flagged = [s >= t for s in scores]
        tp = sum(f and c for f, c in zip(flagged, top_correct))
        fp = sum(f and not c for f, c in zip(flagged, top_correct))
        fn = sum(d and not (f and c) for f, c, d in zip(flagged, top_correct, is_dup))
        b2 = beta * beta
        f1s.append((1 + b2) * tp / ((1 + b2) * tp + b2 * fn + fp) if tp else 0.0)
    best = max(f1s)
    plateau = grid[np.array(f1s) == best]
    return float(plateau[len(plateau) // 2]), float(best)
