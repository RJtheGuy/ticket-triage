import { useEffect, useState } from "react";
import { getHealth } from "./api.js";
import TriageView from "./views/TriageView.jsx";

export default function App() {
  const [health, setHealth] = useState(null);
  const [error, setError] = useState("");

  // Health also carries the model in use (categories, threshold), which the view reuses.
  useEffect(() => {
    getHealth().then(setHealth).catch(() => setError("Il backend non risponde: è avviato?"));
  }, []);

  return (
    <div className="page">
      <header className="top">
        <div>
          <h1>Triage ticket</h1>
          <p className="muted">{health ? health.dominio : "Analisi automatica dei messaggi di supporto"}</p>
        </div>
        {health && (
          <ul className="status" aria-label="Componenti attivi">
            <li><span>Embedding</span>{health.modello.encoder}</li>
            <li><span>Entità</span>{health.ner}</li>
            <li><span>Risposte</span>{health.llm}</li>
          </ul>
        )}
      </header>
      {error && <p className="alert">{error}</p>}
      {health && <TriageView health={health} />}
    </div>
  );
}
