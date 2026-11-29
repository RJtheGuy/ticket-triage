"""One test per pipeline step: fast, no models to download, no Ollama."""
from app.duplicates import BM25, best_threshold
from app.engine import get_engine
from app.extract import extract_details
from app.text import clean_text, text_hash
from app.urgency import score_urgency


def test_extracts_technical_details():
    d = extract_details("Errore 504 su srv-erp-01, vedi INC-20931, PC 10.0.4.27, scrivere a luca.verdi@azienda.it")
    assert d["codici_errore"] == ["504"]
    assert d["server"] == ["srv-erp-01"]
    assert d["ticket_collegati"] == ["INC-20931"]
    assert d["indirizzi_ip"] == ["10.0.4.27"]
    assert d["email"] == ["luca.verdi@azienda.it"]


def test_urgency_levels_and_reasons():
    high = score_urgency("URGENTE: internet è down in tutta la sede, i clienti non riescono a contattarci")
    low = score_urgency("Quando potete mi installate Visio? Nessuna fretta")
    assert high["livello"] == "Alta" and high["motivi"]
    assert low["livello"] == "Bassa"


def test_category_prediction():
    engine = get_engine()
    vec = engine.encoder.encode(["La stampante non stampa, documenti bloccati in coda"])[0]
    result = engine.category.predict(vec)
    assert result["categoria"] == "Hardware e dispositivi"
    assert 0 <= result["confidenza"] <= 1


def test_known_issue_is_flagged_and_unrelated_is_not():
    engine = get_engine()
    for text, expected in [("Da quando ho aggiornato Windows la VPN si disconnette ogni pochi minuti", "K1"),
                           ("Mi servirebbe un mouse nuovo per la postazione", None)]:
        vec = engine.encoder.encode([text])[0]
        res = engine.index.check(text, extract_details(text), vec, engine.threshold)
        assert (res["problema"]["id"] if res["problema"] else None) == expected


def test_bm25_is_normalised_and_ranks_exact_words_first():
    scores = BM25().fit(["errore 504 gestionale", "stampante bloccata", "vpn disconnessa"]).scores("gestionale 504")
    assert scores.argmax() == 0 and 0 < scores.max() <= 1


def test_threshold_calibration_separates_scores():
    threshold, f1 = best_threshold([0.9, 0.8, 0.3, 0.2], [True, True, False, False], [True, True, False, False])
    assert 0.3 <= threshold < 0.8 and f1 == 1.0


def test_cleaning_drops_quoted_history_and_hash_ignores_spacing():
    text = "Nuovo problema   qui\n\nIl giorno lun 30 nov 2026 Mario ha scritto:\n> vecchio messaggio"
    assert clean_text(text) == "Nuovo problema qui"
    assert text_hash("Ciao  Mondo") == text_hash("ciao mondo")
