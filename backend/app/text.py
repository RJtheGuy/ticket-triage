"""Small text helpers shared by the pipeline: cleaning, hashing, tokenising."""
import hashlib
import re

# Where a quoted earlier email starts: everything after it is history, not the new message.
_REPLY_HEADERS = re.compile(
    r"^(?:il giorno .+ ha scritto:|on .+ wrote:|-{2,}\s*messaggio originale\s*-{2,}|from:\s.+|da:\s.+@.+)$",
    re.IGNORECASE)

# Common Italian words that carry no meaning for keyword search (BM25).
STOPWORDS = set("""
a ad al alla alle allo ai agli anche ancora che chi ci come con cui da dal dalla dalle dai degli dei del
della delle dello di e ed è era fa gli ha hanno ho i il in io la le lei lo loro lui ma mi mio ne nei nel
nella nelle no non o per più poi qua quale quando quello questa questo se si sia sono su sua sue sul
sulla suo te ti tra tu tutto un una uno vi voi buongiorno ciao grazie salve saluti cordiali gentili
""".split())


def clean_text(text: str, max_len: int = 5000) -> str:
    """Normalise an incoming message: drop quoted history, tidy whitespace, cap length."""
    kept = []
    for line in text.replace("\r\n", "\n").split("\n"):
        stripped = line.strip()
        if _REPLY_HEADERS.match(stripped):
            break                      # the rest is the quoted conversation
        if stripped.startswith(">"):
            continue                   # quoted line
        kept.append(re.sub(r"[ \t]+", " ", stripped))
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    return cleaned[:max_len]


def text_hash(text: str) -> str:
    """Identity of a message for de-duplication: case and spacing don't matter."""
    return hashlib.sha1(re.sub(r"\s+", " ", text.lower()).strip().encode("utf-8")).hexdigest()


def tokens(text: str) -> list[str]:
    """Lowercase word tokens without stopwords, for BM25."""
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS and len(t) > 1]
