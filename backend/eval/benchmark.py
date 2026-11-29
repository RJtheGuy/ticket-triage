"""Compare candidate models for each task and pick on evidence: python -m eval.benchmark

For every encoder in models.yaml → benchmark.encoders:
  - speed: milliseconds to encode one ticket
  - category: every classifier, 5-fold stratified cross-validation on the labels
    (mean ± std), then trained on all labels and scored on the gold test set
  - duplicates: every method; threshold calibrated on the labels, then recall@1,
    recall@3, MRR, precision and recall on the gold test set

Uses the domain pack files only (not the live database), so runs are repeatable.
Heavy encoders (marked `heavy: true`) are skipped unless --heavy is given;
encoders that can't be loaded are reported, not fatal.
Writes results/benchmark.md, results/benchmark.json and results/benchmark.png.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from app.classify import CategoryModel
from app.duplicates import DuplicateIndex
from app.encoders import build_encoder
from app.engine import calibrate_threshold
from app.extract import extract_details
from app.settings import BACKEND_DIR, domain_data, models


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--heavy", action="store_true", help="include encoders marked heavy")
    parser.add_argument("--out", default=str(BACKEND_DIR / "results"))
    args = parser.parse_args()

    cfg = models()
    bench = cfg["benchmark"]
    labels, gold, issues = domain_data("labels"), domain_data("gold_test"), domain_data("known_issues")
    corpus = [r["text"] for r in labels] + [DuplicateIndex.issue_text(i) for i in issues]
    y = np.array([r["category"] for r in labels])

    results = []
    for name in bench["encoders"]:
        enc_cfg = cfg["encoders"][name]
        if enc_cfg.get("heavy") and not args.heavy:
            results.append({"encoder": name, "saltato": "pesante: usa --heavy"})
            continue
        try:
            start = time.perf_counter()
            encoder = build_encoder(name, corpus, allow_fallback=False)
            load_s = time.perf_counter() - start
        except Exception as exc:  # missing package, no download, not enough memory...
            results.append({"encoder": name, "saltato": f"non disponibile: {str(exc)[:80]}"})
            continue
        print(f"· {name}")
        results.append(evaluate_encoder(name, encoder, load_s, labels, y, gold, issues, bench, cfg))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    report = to_markdown(results, len(labels), len(gold))
    (out / "benchmark.md").write_text(report, encoding="utf-8")
    plot(results, out / "benchmark.png")
    print("\n" + report)


def evaluate_encoder(name, encoder, load_s, labels, y, gold, issues, bench, cfg) -> dict:
    X = encoder.encode([r["text"] for r in labels])
    start = time.perf_counter()
    X_gold = encoder.encode([r["text"] for r in gold])
    ms_per_ticket = (time.perf_counter() - start) * 1000 / len(gold)
    y_gold = [r["category"] for r in gold]

    classifiers = {}
    folds = StratifiedKFold(n_splits=bench["folds"], shuffle=True, random_state=42)
    for kind in bench["classifiers"]:
        cv = []
        for train, test in folds.split(X, y):
            model = CategoryModel(kind, cfg["review_below"]).fit(X[train], list(y[train]))
            cv.append(model.macro_f1(X[test], list(y[test])))
        model = CategoryModel(kind, cfg["review_below"]).fit(X, list(y))
        classifiers[kind] = {"cv_media": round(float(np.mean(cv)), 3), "cv_std": round(float(np.std(cv)), 3),
                             "gold_macro_f1": round(model.macro_f1(X_gold, y_gold), 3)}

    duplicates = {}
    beta = cfg["duplicates"].get("calibration_beta", 1.0)
    for method in bench["duplicate_methods"]:
        index = DuplicateIndex(encoder, extract_details, {**cfg["duplicates"], "method": method}).build(issues)
        calibrated = calibrate_threshold(index, labels, X, beta)
        threshold = calibrated[0] if calibrated else 0.5
        duplicates[method] = {"soglia": threshold, **duplicate_metrics(index, gold, X_gold, threshold)}

    return {"encoder": name, "descrizione": encoder.label, "caricamento_s": round(load_s, 1),
            "ms_per_ticket": round(ms_per_ticket, 2), "classificatori": classifiers, "duplicati": duplicates}


def duplicate_metrics(index, gold, X_gold, threshold) -> dict:
    hits1 = hits3 = rr = 0.0
    tp = fp = fn = 0
    n_dup = sum(1 for r in gold if r.get("duplicate_of"))
    for r, x in zip(gold, X_gold):
        ranked = index.rank(r["text"], extract_details(r["text"]), x)
        want = r.get("duplicate_of")
        ids = [c["id"] for c in ranked]
        if want:
            hits1 += ids[0] == want
            hits3 += want in ids[:3]
            rr += 1 / (ids.index(want) + 1) if want in ids else 0
        got = ids[0] if ranked[0]["somiglianza"] >= threshold else None
        tp += bool(got and got == want)
        fp += bool(got and got != want)
        fn += bool(want and got != want)
    return {"recall@1": round(hits1 / n_dup, 3), "recall@3": round(hits3 / n_dup, 3), "mrr": round(rr / n_dup, 3),
            "precision": round(tp / (tp + fp), 3) if tp + fp else 0.0,
            "recall": round(tp / (tp + fn), 3) if tp + fn else 0.0}


def to_markdown(results: list[dict], n_labels: int, n_gold: int) -> str:
    done = [r for r in results if "saltato" not in r]
    lines = [f"# Benchmark\n\n{n_labels} esempi etichettati (cross-validation), {n_gold} ticket di test (gold).\n",
             "## Categoria · macro-F1\n",
             "| Encoder | ms/ticket | " + " | ".join(f"{k} (CV)" for k in done[0]["classificatori"]) +
             " | Migliore sul gold |" if done else "",
             "|---|---:|" + "---:|" * (len(done[0]["classificatori"]) + 1) if done else ""]
    for r in done:
        cls = r["classificatori"]
        best = max(cls, key=lambda k: cls[k]["gold_macro_f1"])
        cells = " | ".join(f'{v["cv_media"]:.2f} ± {v["cv_std"]:.2f}' for v in cls.values())
        lines.append(f'| {r["encoder"]} | {r["ms_per_ticket"]} | {cells} | {best} {cls[best]["gold_macro_f1"]:.2f} |')
    lines += ["\n## Duplicati · gold\n", "| Encoder | Metodo | Soglia | Recall@1 | Recall@3 | MRR | Precision | Recall |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in done:
        for method, m in r["duplicati"].items():
            lines.append(f'| {r["encoder"]} | {method} | {m["soglia"]:.2f} | {m["recall@1"]:.2f} | {m["recall@3"]:.2f} | '
                         f'{m["mrr"]:.2f} | {m["precision"]:.2f} | {m["recall"]:.2f} |')
    skipped = [r for r in results if "saltato" in r]
    if skipped:
        lines += ["\n## Non valutati\n"] + [f'- {r["encoder"]}: {r["saltato"]}' for r in skipped]
    return "\n".join(lines) + "\n"


def plot(results: list[dict], path: Path) -> None:
    """Quality against speed: the trade-off the model choice is about."""
    try:
        import matplotlib
        import matplotlib.ticker
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # e.g. inside the slim Docker image: tables only
        print("(matplotlib non installato: grafico non generato)")
        return

    done = [r for r in results if "saltato" not in r]
    if not done:
        return
    xs = [r["ms_per_ticket"] for r in done]
    ys = [max(v["cv_media"] for v in r["classificatori"].values()) for r in done]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    ax.scatter(xs, ys, s=64, color="#2a6fdb", edgecolors="white", linewidths=2, zorder=3)
    for r, x, yv in zip(done, xs, ys):
        ax.annotate(r["encoder"], (x, yv), textcoords="offset points", xytext=(8, 4), fontsize=9, color="#1f2933")
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(sorted(set(xs))))  # tick at each model
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g} ms"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(0, 1)
    ax.set_xlabel("tempo per ticket (scala logaritmica)", color="#52606d")
    ax.set_ylabel("macro-F1 categoria (cross-validation)", color="#52606d")
    ax.set_title("Qualità e velocità degli encoder", loc="left", fontsize=12, color="#1f2933")
    ax.grid(color="#e4e7eb", linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#cbd2d9")
    ax.spines["bottom"].set_color("#cbd2d9")
    ax.tick_params(colors="#52606d")
    fig.tight_layout()
    fig.savefig(path)


if __name__ == "__main__":
    main()
