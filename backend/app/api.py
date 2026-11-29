"""HTTP API for the React view. Run with: uvicorn app.api:app --reload"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .engine import get_engine
from .extract import get_spacy
from .settings import domain, domain_data, models, settings
from .text import clean_text
from .workflow import triage


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_engine()   # load models, train, calibrate: before the first request
    get_spacy()
    yield


app = FastAPI(title="Triage ticket", lifespan=lifespan)
# The Vite dev server proxies /api, so CORS only matters when calling the API from elsewhere.
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"], allow_methods=["*"], allow_headers=["*"])


@app.get("/api/health")
def health() -> dict:
    llm = models()["llm"]
    return {
        "dominio": domain()["name"],
        "modello": get_engine().info(),
        "ner": domain().get("spacy_model") if get_spacy() is not None else "solo regex",
        "llm": f"{llm['model']} su {settings.ollama_host}" if llm["enabled"] else "disattivato",
    }


@app.get("/api/samples")
def samples() -> list[dict]:
    return domain_data("samples")


@app.get("/api/known-issues")
def known_issues() -> list[dict]:
    return get_engine().index.issues


class TicketIn(BaseModel):
    text: str = Field(min_length=3, max_length=5000)
    source: str = "manuale"
    with_reply: bool = True
    threshold: float | None = Field(default=None, ge=0, le=1)


@app.post("/api/triage")
def triage_ticket(ticket: TicketIn) -> dict:
    text = clean_text(ticket.text)
    return {"testo": text, "source": ticket.source, **triage(text, ticket.with_reply, ticket.threshold)}
