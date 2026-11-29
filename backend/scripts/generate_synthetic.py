"""Generate varied labelled tickets with the local LLM, for review before use.

    python scripts/generate_synthetic.py --per-category 20

An Agno agent with a structured output (a Pydantic schema) writes N tickets per
category of the domain pack: different tones, typos, log lines, lengths.
The result goes to domain/<pack>/generated_labels.jsonl. REVIEW IT, then copy
the rows you keep into labels.json and restart the backend.

Never use generated tickets as the gold test set: a test set written by the same
model as the training data makes every score look better than it is.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run from anywhere

from agno.agent import Agent  # noqa: E402
from agno.models.ollama import Ollama  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from app.settings import domain, domain_data, models, settings  # noqa: E402
from app.urgency import levels  # noqa: E402


class GeneratedTicket(BaseModel):
    text: str = Field(description="Il messaggio del cliente o la riga di log, realistico")
    urgency: str = Field(description="Urgenza: una tra " + ", ".join(levels()))


class Batch(BaseModel):
    tickets: list[GeneratedTicket]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-category", type=int, default=20)
    parser.add_argument("--out", default=str(settings.domain_dir / "generated_labels.jsonl"))
    args = parser.parse_args()

    llm = models()["llm"]
    agent = Agent(
        model=Ollama(id=llm["model"], host=settings.ollama_host, timeout=300, options={"temperature": 0.9}),
        description=f"Generi dati di esempio realistici per: {domain()['name']}.",
        instructions=[
            "Scrivi in italiano, come scrivono davvero gli utenti: email formali, messaggi brevi, "
            "frasi con errori di battitura, a volte righe di log tecniche.",
            "Varia lunghezza, tono e dettagli (codici errore, nomi di sistemi, orari).",
            "Ogni ticket deve appartenere chiaramente alla categoria richiesta.",
        ],
        output_schema=Batch,
    )

    categories = sorted({r["category"] for r in domain_data("labels")})
    written = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for category in categories:
            run = agent.run(f"Genera {args.per_category} ticket diversi della categoria '{category}'.")
            if not isinstance(run.content, Batch):
                print(f"! {category}: nessun risultato valido ({run.status})")
                continue
            for t in run.content.tickets:
                urgency = t.urgency if t.urgency in levels() else None
                out.write(json.dumps({"text": t.text, "category": category, "urgency": urgency},
                                     ensure_ascii=False) + "\n")
                written += 1
            print(f"· {category}: {len(run.content.tickets)}")
    print(f"\n{written} ticket in {args.out}: controllali, poi copia quelli buoni in labels.json")


if __name__ == "__main__":
    main()
