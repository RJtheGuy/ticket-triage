"""Score the current models on the gold test set: python -m app.evaluate

Category accuracy and macro-F1 (with a per-category report), urgency accuracy,
and duplicate precision/recall at the current threshold and at a range of
thresholds. The gold set is never trained on, so these numbers are honest;
it is small and synthetic, so they show the method, not production quality.
"""
from sklearn.metrics import classification_report

from .engine import get_engine, gold_rows, score_engine


def main() -> None:
    engine = get_engine()
    rows = gold_rows()
    info = engine.info()
    print(f"Encoder {info['encoder']} · classificatore {info['classificatore']} · "
          f"duplicati {info['duplicati']} · {info['esempi']} esempi · {len(rows)} ticket di test\n")

    current = score_engine(engine, rows)
    for key, value in current.items():
        print(f"  {key:<22} {value}")

    X = engine.encoder.encode([r["text"] for r in rows])
    predicted = [engine.category.predict(x)["categoria"] for x in X]
    print("\n" + classification_report([r["category"] for r in rows], predicted, zero_division=0))

    print(f"DUPLICATI per soglia (attuale {engine.threshold:.2f}, {engine.threshold_note})")
    print("  soglia  precision  recall")
    original = engine.threshold
    for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        engine.threshold = t
        s = score_engine(engine, rows)
        print(f"  {t:.2f}    {s['duplicati_precision']:.2f}       {s['duplicati_recall']:.2f}")
    engine.threshold = original


if __name__ == "__main__":
    main()
