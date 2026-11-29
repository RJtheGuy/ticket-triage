"""Step 1 – key details: regex for fixed formats, a word list for systems, spaCy for names.

Regex is exact for things with a fixed shape (codes, IPs, ticket numbers); a
statistical NER model is better for names of people, organisations and places.
Patterns, systems and labels all come from the domain pack (domain.yaml).
"""
import logging
import re
from functools import lru_cache

from .settings import domain

log = logging.getLogger("triage.extract")


@lru_cache(maxsize=1)
def _compiled():
    cfg = domain()["extraction"]
    patterns = {f: re.compile(p, re.IGNORECASE) for f, p in cfg["patterns"].items()}
    strip = re.compile(cfg.get("code_prefixes_to_strip", "^$"), re.IGNORECASE)
    systems = [(re.compile(rf"\b{re.escape(w)}\b"), label) for w, label in cfg["systems"].items()]
    return patterns, strip, systems, cfg.get("spacy_labels", {})


@lru_cache(maxsize=1)
def get_spacy():
    """The domain's spaCy pipeline, or None (then entities come from regex only)."""
    name = domain().get("spacy_model")
    if not name:
        return None
    try:
        import spacy

        return spacy.load(name)
    except Exception as exc:
        log.warning("spaCy model %s unavailable (%s): entities from regex only", name, exc)
        return None


def extract_details(text: str) -> dict[str, list[str]]:
    patterns, strip, systems, spacy_labels = _compiled()
    details: dict[str, list[str]] = {}

    for field, pattern in patterns.items():
        found = [m.group(0) for m in pattern.finditer(text)]
        if field == "codici_errore":
            found = [strip.sub("", f).upper() for f in found]
        if found:
            details[field] = _unique(found)

    lowered = text.lower()
    found_systems = _unique(label for rx, label in systems if rx.search(lowered))
    if found_systems:
        details["sistemi"] = found_systems

    nlp = get_spacy()
    if nlp is not None:
        already = {v.lower() for values in details.values() for v in values}
        for ent in nlp(text).ents:
            field = spacy_labels.get(ent.label_)
            if field and ent.text.lower() not in already:
                details.setdefault(field, [])
                if ent.text not in details[field]:
                    details[field].append(ent.text)
    return details


def _unique(items) -> list[str]:
    return list(dict.fromkeys(items))
