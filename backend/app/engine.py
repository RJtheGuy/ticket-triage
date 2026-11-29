"""The engine: the models the workflow uses, built once at startup from the domain pack.

    labels.json + known_issues.json ──▶ encoder ──▶ category model
                                               └──▶ duplicate index + threshold
"""
from __future__ import annotations

import logging
from functools import lru_cache

from sklearn.metrics import accuracy_score, f1_score

from .classify import CategoryModel
from .duplicates import DuplicateIndex, best_threshold
from .encoders import build_encoder
from .extract import extract_details
from .settings import domain_data, models
from .text import text_hash
from .urgency import score_urgency

log = logging.getLogger("triage.engine")


class Engine:
    def __init__(self, encoder, category: CategoryModel, index: DuplicateIndex,
                 threshold: float, threshold_note: str, n_labels: int):
        self.encoder, self.category, self.index = encoder, category, index
        self.threshold, self.threshold_note = threshold, threshold_note
        self.n_labels = n_labels

    def info(self) -> dict:
        return {"encoder": self.encoder.label, "classificatore": self.category.kind,
                "categorie": self.category.categories, "esempi": self.n_labels,
                "duplicati": self.index.method, "problemi_noti": len(self.index.issues),
                "soglia": round(self.threshold, 3), "soglia_origine": self.threshold_note}


def gold_rows() -> list[dict]:
    """The hand-checked test set. Never trained on."""
    return domain_data("gold_test")


def training_rows() -> list[dict]:
    """Labelled examples, minus anything identical to a gold test ticket:
    a test example that leaks into training would inflate every score."""
    gold = {text_hash(r["text"]) for r in gold_rows()}
    return [r for r in domain_data("labels") if text_hash(r["text"]) not in gold]


def build_engine() -> Engine:
    cfg = models()
    rows, issues = training_rows(), domain_data("known_issues")
    texts = [r["text"] for r in rows]
    encoder = build_encoder(cfg["encoder"], texts + [DuplicateIndex.issue_text(i) for i in issues])

    X = encoder.encode(texts)
    category = CategoryModel(cfg["classifier"], cfg["review_below"]).fit(X, [r["category"] for r in rows])
    index = DuplicateIndex(encoder, extract_details, cfg["duplicates"]).build(issues)
    threshold, note = _threshold(index, rows, X)
    log.info("engine ready: %s, %s, %d examples, threshold %.2f (%s)",
             encoder.label, category.kind, len(rows), threshold, note)
    return Engine(encoder, category, index, threshold, note, len(rows))


def _threshold(index: DuplicateIndex, rows: list[dict], X) -> tuple[float, str]:
    setting = models()["duplicates"]["threshold"]
    if setting != "auto":
        return float(setting), "impostata in models.yaml"
    beta = models()["duplicates"].get("calibration_beta", 1.0)
    calibrated = calibrate_threshold(index, rows, X, beta)
    if calibrated is None:
        return 0.5, "valore di base: servono almeno 3 duplicati etichettati per calibrarla"
    threshold, f, n_dups = calibrated
    return threshold, f"calibrata su {n_dups} duplicati etichettati (F{beta:g} {f:.2f})"


def calibrate_threshold(index: DuplicateIndex, rows: list[dict], X, beta: float = 1.0):
    """Best F-beta threshold on labelled examples, or None with fewer than 3 duplicates."""
    known = {i["id"] for i in index.issues}
    labelled = [(r, x) for r, x in zip(rows, X) if not r.get("duplicate_of") or r["duplicate_of"] in known]
    n_dups = sum(1 for r, _ in labelled if r.get("duplicate_of"))
    if n_dups < 3:
        return None
    scores, correct, is_dup = [], [], []
    for r, x in labelled:
        best = index.rank(r["text"], extract_details(r["text"]), x)[0]
        scores.append(best["somiglianza"])
        correct.append(best["id"] == r.get("duplicate_of"))
        is_dup.append(bool(r.get("duplicate_of")))
    threshold, f = best_threshold(scores, correct, is_dup, beta)
    return threshold, f, n_dups


def score_engine(engine: Engine, rows: list[dict] | None = None) -> dict:
    """Metrics on the gold test set: the yardstick for every model change."""
    rows = rows if rows is not None else gold_rows()
    X = engine.encoder.encode([r["text"] for r in rows])
    true_cat = [r["category"] for r in rows]
    pred_cat = [engine.category.predict(x)["categoria"] for x in X]
    tp = fp = fn = 0
    for r, x in zip(rows, X):
        res = engine.index.check(r["text"], extract_details(r["text"]), x, engine.threshold)
        got = res["problema"]["id"] if res["problema"] else None
        want = r.get("duplicate_of")
        tp += bool(got and got == want)
        fp += bool(got and got != want)
        fn += bool(want and got != want)
    urg = [r for r in rows if r.get("urgency")]
    return {
        "ticket": len(rows),
        "categoria_accuracy": round(accuracy_score(true_cat, pred_cat), 3),
        "categoria_macro_f1": round(f1_score(true_cat, pred_cat, average="macro", zero_division=0), 3),
        "urgenza_accuracy": round(accuracy_score([r["urgency"] for r in urg],
                                                 [score_urgency(r["text"])["livello"] for r in urg]), 3) if urg else None,
        "duplicati_precision": round(tp / (tp + fp), 3) if tp + fp else 0.0,
        "duplicati_recall": round(tp / (tp + fn), 3) if tp + fn else 0.0,
    }


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Built on first use (the API builds it at startup), then reused."""
    return build_engine()
