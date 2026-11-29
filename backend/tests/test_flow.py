"""End-to-end: the workflow and the API."""
from fastapi.testclient import TestClient

from app.api import app
from app.workflow import triage


def test_workflow_returns_every_step_and_a_template_reply():
    out = triage("La multifunzione del secondo piano ha la coda di stampa bloccata")
    assert set(out) >= {"dettagli", "categoria", "urgenza", "duplicati", "risposta", "tempi_ms"}
    assert out["duplicati"]["problema"]["id"] == "K4"
    assert out["risposta"]["fonte"].startswith("modello di riserva")


def test_workflow_can_skip_the_reply_and_override_the_threshold():
    out = triage("La VPN si disconnette dopo l'aggiornamento di Windows", with_reply=False, threshold=0.99)
    assert out["risposta"] is None
    assert out["duplicati"]["problema"] is None and out["duplicati"]["soglia"] == 0.99


def test_api_triage_and_samples():
    with TestClient(app) as client:
        r = client.post("/api/triage", json={"text": "Outlook chiede sempre la password dopo il cambio"})
        assert r.status_code == 200 and r.json()["duplicati"]["problema"]["id"] == "K2"
        assert client.post("/api/triage", json={"text": "x"}).status_code == 422
        assert len(client.get("/api/samples").json()) == 8
        assert client.get("/api/health").json()["modello"]["esempi"] > 0
