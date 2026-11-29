"""Text representations: every encoder turns texts into L2-normalised vectors,
so cosine similarity is a plain dot product everywhere else in the code.

Encoders are declared in models.yaml; `build_encoder(name)` creates one.
"""
from __future__ import annotations

import logging

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .settings import models

log = logging.getLogger("triage.encoders")


def _normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


class TfidfEncoder:
    """Lexical vectors. Must be fitted on a corpus; words unseen at fit time are ignored."""

    def __init__(self, name: str, cfg: dict, corpus: list[str]):
        self.name = name
        self.label = f"TF-IDF ({'n-grammi di caratteri' if cfg['analyzer'] != 'word' else 'parole'})"
        self._vec = TfidfVectorizer(analyzer=cfg["analyzer"], ngram_range=tuple(cfg["ngram_range"]),
                                    sublinear_tf=True, lowercase=True)
        self._vec.fit(corpus)

    def encode(self, texts: list[str]) -> np.ndarray:
        return _normalise(self._vec.transform(texts).toarray())


class SentenceEncoder:
    """Semantic vectors from a pre-trained sentence-transformers model (no fitting)."""

    def __init__(self, name: str, cfg: dict):
        from sentence_transformers import SentenceTransformer  # imported lazily: heavy

        self.name = name
        self.label = f"sentence-transformers ({cfg['name']})"
        self._prefix = cfg.get("prefix", "")
        self._model = SentenceTransformer(cfg["name"])

    def encode(self, texts: list[str]) -> np.ndarray:
        texts = [self._prefix + t for t in texts]
        return np.asarray(self._model.encode(texts, normalize_embeddings=True, batch_size=32))


def build_encoder(name: str, corpus: list[str], allow_fallback: bool = True):
    """Create the encoder `name`; if it can't load, fall back to `fallback_encoder`."""
    cfg = models()["encoders"][name]
    try:
        if cfg["type"] == "tfidf":
            return TfidfEncoder(name, cfg, corpus)
        if cfg["type"] == "sentence-transformers":
            return SentenceEncoder(name, cfg)
        raise ValueError(f"unknown encoder type {cfg['type']!r}")
    except Exception as exc:
        fallback = models()["fallback_encoder"]
        if not allow_fallback or name == fallback:
            raise
        log.warning("encoder %s unavailable (%s): using %s", name, exc, fallback)
        return build_encoder(fallback, corpus, allow_fallback=False)
