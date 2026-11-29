import { useEffect, useState } from "react";
import { getSamples, triage } from "../api.js";
import TicketCard from "../TicketCard.jsx";

export default function TriageView({ health }) {
  const [samples, setSamples] = useState([]);
  const [text, setText] = useState("");
  const [withReply, setWithReply] = useState(true);
  const [threshold, setThreshold] = useState(health.modello.soglia);
  const [tickets, setTickets] = useState([]); // newest first, each with a status

  useEffect(() => { getSamples().then(setSamples).catch(() => {}); }, []);

  // Show a placeholder card at once, then fill it when the API answers.
  async function analyse(message, source = "manuale") {
    const key = crypto.randomUUID();
    setTickets((list) => [{ key, source, testo: message, status: "loading" }, ...list]);
    try {
      const result = await triage(message, { withReply, threshold, source });
      setTickets((list) => list.map((t) => (t.key === key ? { ...t, ...result, status: "done" } : t)));
    } catch (e) {
      setTickets((list) => list.map((t) => (t.key === key ? { ...t, status: "error", error: e.message } : t)));
    }
  }

  async function analyseAll() {
    for (const s of samples) await analyse(s.text, s.source); // one at a time: the local LLM is sequential
  }

  function submit(e) {
    e.preventDefault();
    if (text.trim().length < 3) return;
    analyse(text.trim());
    setText("");
  }

  return (
    <div className="layout">
      <aside className="panel">
        <form onSubmit={submit}>
          <label htmlFor="msg" className="label">Nuovo messaggio</label>
          <textarea id="msg" rows={6} value={text} onChange={(e) => setText(e.target.value)}
            placeholder="Incolla un'email, un messaggio o una riga di log…" />
          <label className="check">
            <input type="checkbox" checked={withReply} onChange={(e) => setWithReply(e.target.checked)} />
            Genera bozza di risposta
          </label>
          <label className="label" htmlFor="th">
            Soglia duplicati: <strong>{threshold.toFixed(2)}</strong>
            <span className="muted small"> ({health.modello.soglia_origine})</span>
            <input id="th" type="range" min="0.1" max="0.95" step="0.01" value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))} />
          </label>
          <button className="primary" type="submit" disabled={text.trim().length < 3}>Analizza</button>
        </form>

        <div className="samples">
          <div className="row">
            <h2>Esempi</h2>
            <button type="button" className="ghost" onClick={analyseAll} disabled={!samples.length}>Analizza tutti</button>
          </div>
          <ul>
            {samples.map((s) => (
              <li key={s.id}>
                <span className="source">{s.source}</span>
                <p>{s.text.length > 110 ? `${s.text.slice(0, 110)}…` : s.text}</p>
                <button type="button" className="link" onClick={() => analyse(s.text, s.source)}>Analizza</button>
              </li>
            ))}
          </ul>
        </div>
      </aside>

      <main className="results">
        {tickets.length === 0 && (
          <p className="empty">Nessun ticket analizzato. Scrivi un messaggio o prova uno degli esempi.</p>
        )}
        {tickets.map((t) => <TicketCard key={t.key} ticket={t} />)}
      </main>
    </div>
  );
}
