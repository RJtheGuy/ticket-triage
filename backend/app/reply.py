"""Step 5 – draft reply: an Agno agent on a local model, with a template fallback.

The only step that *generates* text, so the only one that uses a language model.
The agent receives the results of the other steps as context (it doesn't
re-classify anything) and never blocks the app: if Ollama is off or slow, the
domain's template reply is used. Wording lives in domain.yaml.
"""
import logging
from functools import lru_cache

from agno.agent import Agent
from agno.models.ollama import Ollama

from .settings import domain, models, settings

log = logging.getLogger("triage.reply")


@lru_cache(maxsize=1)
def get_reply_agent() -> Agent:
    llm = models()["llm"]
    return Agent(
        name="Redattore risposte",
        model=Ollama(id=llm["model"], host=settings.ollama_host, timeout=settings.llm_timeout,
                     options={"temperature": llm["temperature"]}),
        instructions=domain()["reply"]["instructions"],
        markdown=False,
    )


def build_prompt(text: str, analysis: dict) -> str:
    issue = analysis["duplicati"]["problema"]
    known = (f'Problema noto {issue["id"]} – {issue["title"]} (stato: {issue["status"]}). '
             f'Soluzione temporanea: {issue["workaround"]}') if issue else "Nessun problema noto collegato."
    details = "; ".join(f"{k}: {', '.join(v)}" for k, v in analysis["dettagli"].items()) or "nessuno"
    return (f"Ticket ricevuto:\n{text}\n\n"
            f"Analisi automatica:\n- Categoria: {analysis['categoria']['categoria']}\n"
            f"- Urgenza: {analysis['urgenza']['livello']}\n- Dettagli: {details}\n- {known}\n\n"
            "Scrivi la bozza di risposta.")


def draft_reply(text: str, analysis: dict) -> dict:
    llm = models()["llm"]
    if llm["enabled"]:
        result = get_reply_agent().run(build_prompt(text, analysis))
        # Agno reports a failed run (e.g. Ollama unreachable) as a status, not an exception.
        content = (result.content or "").strip() if str(result.status).endswith("completed") else ""
        if content:
            return {"testo": content, "fonte": f"{llm['model']} via Ollama (Agno)"}
        log.warning("LLM reply unavailable (%s): using the template", result.status)
    return {"testo": template_reply(analysis), "fonte": "modello di riserva (template)"}


def template_reply(analysis: dict) -> str:
    t = domain()["reply"]["template"]
    issue = analysis["duplicati"]["problema"]
    lines = [t["greeting"], t["received"].format(category=analysis["categoria"]["categoria"].lower())]
    if issue:
        lines.append(t["known_issue"].format(title=issue["title"].lower(), status=issue["status"].lower()))
        if issue.get("workaround"):
            lines.append(t["workaround"].format(workaround=issue["workaround"]))
    lines.append(t["urgent"] if analysis["urgenza"]["livello"] == "Alta" else t["normal"])
    lines.append(t["closing"])
    return "\n".join(lines)
