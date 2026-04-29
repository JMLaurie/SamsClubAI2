# GenAI Forecast Anomaly Assistant
**Sam's Club Store Forecast Intelligence — Phases 3–6**

AI-powered demand anomaly detection and ordering recommendations for club managers.

---

## Dataset
**`data/_Clone__KPI_outcome_ext_fst_lh.csv`**
106 source columns including forecast values from Prophet, XGBoost, Naive, and Original models,
AI explainability summaries, rolling/seasonal features, calendar flags, and sales metrics.
The file contains 388 SKU-day observations; 121 rows include selected-model outputs used for
model-comparison metrics. See `data/data_dictionary_KPI_outcome.csv` for full column descriptions.

---

## Architecture

```
_Clone__KPI_outcome_ext_fst_lh.csv
    │
    ├── Phase 4 · Data Ingestion (data_ingestion.py)
    │       CSV load, type casting, feature engineering
    │
    ├── Phase 4 · FAISS Vector Store (vector_store.py)
    │       sentence-transformers embeddings (all-MiniLM-L6-v2)
    │
    ├── Phase 3 · LangChain / Ollama LLM (llm_config.py)
    │       llama3.2 / mistral / gemma2 · Prompt Library · Context Summarizer
    │
    ├── Phase 4 · RAG Pipeline (rag_pipeline.py)
    │       retrieve → generate · multi-turn chat history
    │
    ├── Phase 5 · Streamlit UI (app.py — 5 tabs)
    │       Dashboard · AI Order Advisor · Alert Explorer
    │       Model Insights · System Health
    │
    └── Phase 6 · Integration & Monitoring (integration_pipeline.py / performance_monitor.py)
            ForecastAssistant orchestrator · Latency logging · Health checks
            Optional Airflow DAG concept for daily orchestration
```

---

## Quick Start

### 1. Install dependencies
```bash
chmod +x setup.sh
./setup.sh
```
Or manually:
```bash
pip install -r requirements.txt
```

### 2. (Optional) Install Ollama for AI mode
```bash
curl -fsSL https://ollama.ai/install.sh | sh
ollama pull llama3.2   # ~2 GB, one-time download
```

### 3. Run
```bash
# Terminal 1 (if using Ollama)
ollama serve

# Terminal 2
streamlit run app.py
```
Open http://localhost:8501

---

## LLM Models (all free via Ollama)

| Model     | Size  | RAM needed | Best for              |
|-----------|-------|------------|-----------------------|
| llama3.2  | 2 GB  | 4 GB       | Fast, good quality    |
| mistral   | 4 GB  | 8 GB       | Better reasoning      |
| gemma2    | 1.5 GB| 3 GB       | Lowest resource use   |

> **No Ollama?** The app works in rule-based fallback mode using playbook logic
> and retrieved context. Zero API keys needed.

---

## Project Structure

```
genai_forecast_assistant/
├── app.py                          ← Streamlit entry point (Phase 5)
├── requirements.txt
├── setup.sh
├── README.md
├── data/
│   └── _Clone__KPI_outcome_ext_fst_lh.csv
│   └── data_dictionary_KPI_outcome.csv
├── airflow/
│   └── dags/
│       └── forecast_assistant_daily.py
├── outputs/
│   ├── logs/                       ← Query logs (JSONL)
│   └── vector_store/               ← FAISS index (auto-generated)
└── src/
    ├── phase3/
    │   ├── llm_config.py           ← Ollama LLM initialisation
    │   ├── prompt_library.py       ← All prompt templates + playbook rules
    │   └── context_summarizer.py   ← Row-to-text conversion for embedding
    ├── phase4/
    │   ├── data_ingestion.py       ← CSV load + feature engineering
    │   ├── model_metrics.py        ← Model comparison + coverage metrics
    │   ├── vector_store.py         ← FAISS build/load/search
    │   └── rag_pipeline.py         ← RAG QA, explanation, recommendation
    ├── phase5/                     ← UI logic lives in app.py
    └── phase6/
        ├── daily_pipeline_tasks.py ← Airflow-callable task functions
        ├── integration_pipeline.py ← ForecastAssistant orchestrator
        └── performance_monitor.py  ← Latency tracking + logging
```

---

## App Tabs

| Tab | What it does |
|-----|-------------|
| 📊 Dashboard | KPI cards, sales trend with EWMA overlay, model comparison charts, forecast correction, alert table |
| 🤖 AI Order Advisor | RAG-powered conversational QA with source citations and quick-question buttons |
| 🔍 Alert Explorer | Filter anomalies by severity/class; per-row Explain + Recommend; pre-computed AI explanations |
| 📈 Model Insights | Prophet vs XGBoost vs Naive vs Original agreement matrix, sales-lost comparison, accuracy metrics, rolling anomaly count |
| ⚙️ System Health | Health checks, latency metrics, data coverage, query log export |

---

## Optional Airflow Concept

The Airflow DAG is intentionally optional so the Streamlit app remains lightweight.
If Airflow is available in a separate orchestration environment, place this project
on the Airflow Python path and load:

```text
airflow/dags/forecast_assistant_daily.py
```

The conceptual 2 AM daily workflow validates the data, summarizes model comparison
metrics, refreshes the FAISS vector store, and writes a daily JSON health summary.

---

## Playbook Rules (no LLM needed)

| Classification | Immediate Action        |
|----------------|-------------------------|
| under          | Increase next order 20–30% |
| over           | Reduce next order 15–25%   |
| insufficient   | Manual review / model switch |
| good           | No action required        |
