import { useEffect, useState } from "react";

const DETAIL_LABELS = {
  codici_errore: "Codici errore", ticket_collegati: "Ticket collegati", indirizzi_ip: "Indirizzi IP",
  email: "Email", server: "Server", numeri_fattura: "Fatture", sistemi: "Sistemi",
  persone: "Persone", organizzazioni: "Organizzazioni", luoghi: "Luoghi",
};

const pct = (x) => `${Math.round(x * 100)}%`;
const ms = (v) => (v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${v} ms`);
const n2 = (x) => x.toFixed(2);

export default function TicketCard({ ticket }) {
  if (ticket.status === "loading") {
    return (
      <article className="card loading" aria-busy="true">
        <p className="message">{ticket.testo}</p>
        <p className="muted">Analisi in corso…</p>
      </article>
    );
  }
  if (ticket.status === "error") {
    return (
      <article className="card">
        <p className="message">{ticket.testo}</p>
        <p className="alert">{ticket.error}</p>
      </article>
    );
  }

  const { categoria, urgenza, duplicati, dettagli, risposta, tempi_ms } = ticket;
  return (
    <article className="card">
      <div className="tags">
        <span className={`tag urgency ${urgenza.livello.toLowerCase()}`}>Urgenza {urgenza.livello}</span>
        <span className="tag">{categoria.categoria} · {pct(categoria.confidenza)}</span>
        {categoria.da_verificare && (
          <span className="tag warn" title={`Alternativa: ${categoria.alternativa}`}>Categoria da verificare</span>
        )}
        <span className="tag subtle">{ticket.source}</span>
      </div>

      <p className="message">{ticket.testo}</p>

      <Duplicate duplicati={duplicati} />

      <div className="grid">
        <section>
          <h3>Dettagli estratti</h3>
          {Object.keys(dettagli).length === 0 ? <p className="muted small">Nessuno</p> : (
            <dl>
              {Object.entries(dettagli).map(([k, v]) => (
                <div key={k}><dt>{DETAIL_LABELS[k] ?? k}</dt><dd>{v.join(", ")}</dd></div>
              ))}
            </dl>
          )}
        </section>
        <section>
          <h3>Perché urgenza {urgenza.livello.toLowerCase()} (punteggio {urgenza.punteggio})</h3>
          {urgenza.motivi.length ? (
            <ul className="reasons">{urgenza.motivi.map((m) => <li key={m}>{m}</li>)}</ul>
          ) : <p className="muted small">Nessuna regola attivata: livello di base.</p>}
        </section>
      </div>

      {risposta && <Reply reply={risposta} />}

      <p className="timings">{Object.entries(tempi_ms).map(([step, v]) => `${step} ${ms(v)}`).join(" · ")}</p>
    </article>
  );
}

function Duplicate({ duplicati }) {
  const p = duplicati.problema;
  if (!p) {
    const top = duplicati.piu_simili[0];
    return (
      <p className="muted small">
        Nessun duplicato sopra la soglia {n2(duplicati.soglia)}
        {top && ` · più simile: ${top.id} (${n2(top.somiglianza)})`}
      </p>
    );
  }
  return (
    <div className="duplicate" role="status">
      <strong>Possibile duplicato di {p.id}: {p.title}</strong>
      <span>
        Somiglianza {n2(p.somiglianza)} (soglia {n2(duplicati.soglia)}, metodo {duplicati.metodo}): coseno {n2(p.coseno)},
        parole chiave {n2(p.bm25)}{p.bonus > 0 && `, +${n2(p.bonus)} per segnali in comune (${p.segnali_comuni.join(", ")})`}
      </span>
      <span>Stato: {p.status}</span>
      {p.workaround && <span>Soluzione temporanea: {p.workaround}</span>}
    </div>
  );
}

function Reply({ reply }) {
  const [draft, setDraft] = useState(reply.testo);
  const [copied, setCopied] = useState(false);
  useEffect(() => setDraft(reply.testo), [reply.testo]);

  async function copy() {
    await navigator.clipboard.writeText(draft);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  }

  return (
    <section className="reply">
      <div className="row">
        <h3>Bozza di risposta</h3>
        <span className="muted small">{reply.fonte}</span>
      </div>
      <textarea rows={6} value={draft} onChange={(e) => setDraft(e.target.value)} aria-label="Bozza di risposta modificabile" />
      <button type="button" className="ghost" onClick={copy}>{copied ? "Copiata" : "Copia"}</button>
    </section>
  );
}
