# Semantic Ticket Triage · Agno + React

Paste a support message or an incident log line (in Italian) and get back:

1. **Key details**: error codes, servers, IPs, linked tickets, invoice numbers, systems, people
2. **Category**, with a confidence score and a "da verificare" flag when unsure
3. **Urgency** (Alta / Media / Bassa), with the rules that fired
4. **Possible duplicate** of a known issue, with the score broken down
5. **Draft reply**, written by a local LLM (Mistral via Ollama), editable

Everything runs locally: no API keys, no ticket text leaves the machine.

![Screenshot](docs/screenshot.png)

## Run it with Docker

```bash
cp .env.example .env          # optional: port, where Ollama runs
docker compose up --build     # http://localhost:8080
```

The first start downloads the embedding model (~470 MB, kept in a volume) and trains
the category model; the frontend waits until the backend is ready.

**Local LLM (optional)**: without it, replies come from a template.
Ollama on the same PC works with the default `OLLAMA_HOST=http://host.docker.internal:11434`;
if the backend can't reach it, make Ollama listen on all interfaces (`OLLAMA_HOST=0.0.0.0`
where Ollama runs) and restart it. Ollama in Docker too: set `OLLAMA_HOST=http://ollama:11434`
in `.env`, then `docker compose --profile ollama up -d` and `docker compose exec ollama ollama pull mistral`.

```bash
docker compose logs -f backend          # what the backend is doing
docker compose restart backend          # after editing models.yaml or the domain pack (mounted from your folder)
docker compose exec backend python -m app.evaluate
docker compose exec backend python -m eval.benchmark --out /tmp/results
```

## Run it without Docker

```bash
cd backend
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m spacy download it_core_news_md
uvicorn app.api:app --reload --port 8000
```

```bash
cd frontend
npm install
npm run dev                        # http://localhost:5173
```

Optional: `ollama pull mistral`. To skip the embedding download, set `ENCODER=tfidf_char` in `backend/.env`.
Don't set `OLLAMA_API_KEY`: with it, Agno sends requests to Ollama's cloud.

## How it works

```
message ──▶ Agno Workflow "Triage ticket" (fixed order, each step a plain function)
              1 dettagli   regex + word list + spaCy NER                   ~1 ms
              2 categoria  encoder ▶ logistic regression ▶ confidence      ~5 ms
              3 urgenza    weighted rules from domain.yaml                 <1 ms
              4 duplicati  0.7 × cosine + 0.3 × BM25 + shared-signal bonus ~5 ms
              5 risposta   Agno Agent ▶ Mistral on Ollama (template fallback)  seconds
        ──▶ FastAPI /api/triage ──▶ React view
```

**Where Agno is used**
- The **Workflow** runs the five steps in order and passes results between them by name.
- An **Agent** (Mistral via Ollama) writes the reply from the results of steps 1–4; if Ollama
  is unreachable, Agno reports a failed run and the template is used instead.
- An Agent with **structured output** (`scripts/generate_synthetic.py`) generates varied
  training tickets as validated Pydantic objects.

**Why a Workflow and not one agent with tools?** A small local model (7B) is not reliable at
choosing tools, and triage must be predictable. Machine learning does the labelling (fast,
testable, explainable); the LLM only writes. With a larger model, the same functions could be
passed to an agent as `tools=[...]`.

## Choosing models: the data science part

Every choice is a line in `models.yaml`, and `python -m eval.benchmark` compares the alternatives.

| Task | Default | Alternatives in the benchmark | Why the default |
| --- | --- | --- | --- |
| Text representation | `paraphrase-multilingual-MiniLM-L12-v2` | TF-IDF words, TF-IDF character n-grams, multilingual-e5 small/base, bge-m3 | Multilingual, trained on paraphrases (the duplicate problem), fast on CPU. Bigger models only if the benchmark shows the gain is worth the latency |
| Category | Logistic regression on frozen embeddings | Linear SVM (calibrated), k-NN, nearest centroid | Works with tens of examples per class, gives probabilities, retrains in milliseconds |
| Urgency | Weighted rules (`domain.yaml`) | – | A business policy: must be readable and editable; reliable urgency labels rarely exist. Measured on the gold set |
| Key details | Regex + spaCy `it_core_news_md` | – | Regex is exact for fixed formats; NER for names. Deterministic and testable, unlike LLM extraction |
| Duplicates | Hybrid: 0.7 × cosine + 0.3 × BM25, + bonus for a shared error code or system | Cosine only, BM25 only | Embeddings catch paraphrases, BM25 catches exact rare words, the bonus catches terse logs |
| Duplicate threshold | `auto`: calibrated with F2 on labelled duplicates | A fixed number | Chosen from data; F2 because a missed duplicate costs more than a flag a human dismisses |
| Reply | Mistral 7B via Ollama, temperature 0.3 | Any Ollama model | The only generative step; local for privacy; template fallback |

**How to pick, case by case**

| If the problem is… | Use |
| --- | --- |
| A label, with tens to hundreds of examples | Frozen embeddings + linear model |
| A label, with thousands of examples | Fine-tune a transformer |
| A label, with no examples yet | Rules, or similarity to category descriptions |
| Fixed formats (codes, IPs, IDs) | Regex |
| Finding the same meaning in other words | Sentence embeddings (bi-encoder) |
| Finding exact rare words, codes, jargon | BM25 |
| Precision on the top few results | Re-rank them with a cross-encoder |
| Writing text | An LLM, sized to the hardware, with a fallback |

## Measuring

```bash
cd backend
pytest -q                          # 10 tests: every step, the workflow, the API
python -m app.evaluate             # current models on the gold test set
python -m eval.benchmark           # compare encoders, classifiers, duplicate methods (--heavy for big models)
jupyter notebook notebooks/error_analysis.ipynb
```

- **Gold test set** (`gold_test.json`, 40 tickets): hand-checked, never trained on; labels
  identical to a gold ticket are filtered out of training automatically.
- **Cross-validation** (5-fold, stratified) gives mean ± std, more honest than one split on small data.
  A large gap between CV and gold means the gold set is too similar to the training data.
- **The benchmark** writes `results/benchmark.md`, `.json` and a quality-vs-speed chart.
- **The notebook**: confusion matrix, misclassified tickets, the automatic-vs-review trade-off
  for the confidence threshold, and how well the duplicate threshold separates the two groups.

The example data is synthetic and small: the numbers show the method, not production quality.

## Configuration

- `backend/models.yaml`: which model each task uses, the duplicate method and threshold, the LLM.
- `backend/domain/it_helpdesk/`: everything specific to one help desk: urgency rules, extraction
  patterns, reply wording (`domain.yaml`), labelled examples, gold test set, known issues, examples.
  Copy the folder and set `DOMAIN_DIR` to adapt it to another ticket office.
- `backend/.env` (or `.env` for Docker): Ollama host, quick overrides (`ENCODER`, `LLM_ENABLED`, `OLLAMA_MODEL`).

## Project structure

```
docker-compose.yml        backend + frontend (+ optional Ollama)
backend/
  models.yaml             model choice per task, benchmark candidates
  domain/it_helpdesk/     rules and data of the example help desk
  app/
    workflow.py           the Agno Workflow: five steps and how results flow
    engine.py             builds the models at startup; metrics on the gold set
    encoders.py           TF-IDF and sentence-transformers behind one interface
    classify.py           category classifiers and confidence
    duplicates.py         BM25, cosine, hybrid, signal bonus, threshold calibration
    extract.py            regex, systems, spaCy entities
    urgency.py            rule scoring
    reply.py              Agno Agent on Ollama, prompt, template
    api.py                FastAPI endpoints
    evaluate.py           metrics on the gold set
    settings.py, text.py  configuration loading; cleaning and tokens
  eval/benchmark.py       model comparison
  notebooks/              error analysis
  scripts/                synthetic data generator (Agno structured output)
  tests/                  pytest
frontend/src/
  App.jsx, views/TriageView.jsx, TicketCard.jsx, api.js
```

## How it would grow

Not built here, to keep the prototype small, but the structure is ready for:
a database of processed tickets, import of CSV/JSON files, operator feedback (confirm or
correct a category, reject a duplicate) feeding retraining, model versions with rollback,
monitoring of confidence, corrections and drift, and roles for operators, team leads and admins.
