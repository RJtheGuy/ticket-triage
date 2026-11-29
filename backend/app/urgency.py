"""Step 3 – urgency from transparent rules, with the reasons behind the score.

Urgency is a business policy, so it's written as rules the help desk can read
and change in domain.yaml. Each message starts at `base`; every matching rule
adds or removes points; the total maps to a level. `python -m app.evaluate`
measures the rules on the gold test set.
"""
import re
from functools import lru_cache

from .settings import domain


@lru_cache(maxsize=1)
def _rules():
    cfg = domain()["urgency"]
    rules = [(re.compile(r["pattern"], re.IGNORECASE), r["points"], r["reason"]) for r in cfg["rules"]]
    levels = sorted(cfg["levels"].items(), key=lambda kv: kv[1], reverse=True)
    return cfg["base"], rules, levels, cfg["fallback_level"]


def score_urgency(text: str) -> dict:
    base, rules, levels, fallback = _rules()
    score, reasons = base, []
    for pattern, points, reason in rules:
        if pattern.search(text):
            score += points
            reasons.append(f"{reason} ({points:+d})")
    level = next((name for name, minimum in levels if score >= minimum), fallback)
    return {"livello": level, "punteggio": score, "motivi": reasons}


def levels() -> list[str]:
    _, _, lv, fallback = _rules()
    return [name for name, _ in lv] + [fallback]
