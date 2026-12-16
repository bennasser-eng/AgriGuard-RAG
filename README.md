# AgriGuard-RAG

AgriGuard-RAG is a Retrieval-Augmented Generation (RAG) system designed to answer regulatory and technical queries regarding French agricultural phytosanitary products (E-Phy database).

By combining an **intent router**, **hybrid vector retrieval**, and **automated reasoning pipelines**, AgriGuard ensures **deterministic compliance verification** while **handling complex multi-constraint queries**.

## Architecture Overview

```text
[User Query]
     │
     ▼
┌────────────────────────────────────────┐
│ Intent Router                          │
│  - Heuristic Engine (keywords,         │
│    numerical constraints)              │
│  - LLM Classifier via Groq             │
│    (gpt-oss-20b / qwen3.8-27b)         │
└───────────────┬────────────────────────┘
                │
    ┌───────────┴───────────┐
    ▼                       ▼
[SIMPLE]              [COMPLEX]
    │                       │
    ▼                       ▼
 Hybrid Search RAG    Reasoning Agent
 - Dense MiniLM       - Multi-step
   via fastembed        decomposition
 - Sparse BM25        - Groq gpt-oss-120b
 - Qdrant Cloud
    │
    ▼
[HORS_CONTEXT] → small LLM
  1 sentence, no RAG, no AMM/dose
```

The semantic cache was removed (Dec 2026): it loaded a second copy of the MiniLM model and exceeded the 512 MB free tier on Render. Greetings and off-topic queries are now handled by a small LLM (temperature 0.3, for varied wording), after the router.

## Features Implemented (Current State)

### 1. Data Pipeline & Structuring
* 5,277 structured JSON chunks from E-Phy, with precise regulatory metadata (`numero_amm`, `culture`, `type_usage`, `dar_jours`).
* Cultures in the database: Blé, Orge, Maïs, Maïs doux, Tournesol, Porte graine - Maïs. No vine, rapeseed, apple or tomato.

### 2. Intent Router & Orchestrator
* Heuristic Filter: immediately traps explicit patterns (exclusions like `"sans"`, tank mixes `"mélange"`, numerical constraints like `DAR < 30j`).
* LLM Classifier via Groq for ambiguous queries, replacing the former TF-IDF + Logistic Regression model (removed for memory reasons on the free tier).
* Orchestrator: routes to Simple RAG (`openai/gpt-oss-20b`), Reasoning Agent (`openai/gpt-oss-120b`), or small LLM for HORS_CONTEXT.

### 3. Hybrid Vector Storage (Qdrant Cloud)
* Dual Embeddings:
  * Dense: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` via fastembed.
  * Sparse: `Qdrant/bm25` for exact-match retrieval on regulatory IDs (AMM) and active substances.
* Single-Stage Filtering: native metadata indexes for instant filtering on `culture`, `numero_amm`, `type_usage`.
* Ranking: Reciprocal Rank Fusion (RRF), deduplication by (numero_amm, culture, type_usage).

### 4. Backend API (FastAPI)
* `GET /health` — Qdrant status.
* `POST /api/ask` — question + generation, with sources and complexity.
* `POST /api/search` — retrieval only, no generation, for debugging and evaluation.
* `POST /api/ask/stream` — chunked SSE streaming (generation is one-shot, delivery is chunked).
* Auth: Postgres + SQLAlchemy, bcrypt passwords, JWT HS256 (7 days).
* Limits (server-side, before any Groq call): guest 5 messages/day, free account 30 messages/day, 429 when exceeded.
* History: conversations saved for logged-in users only (GET / DELETE `/api/conversations`).

### 5. Frontend (React)
* Vite + React + TypeScript, deployed on Vercel: https://agri-guard-rag.vercel.app/
* Chat like ChatGPT, culture filter, Markdown answers, source cards (E-Phy), streaming display with auto-scroll, conversation list in the sidebar, login / register.

## Deployment
* Frontend: Vercel (free).
* Backend: Render, free plan 512 MB — see `requirements.txt` (slim, no torch / sentence-transformers).
* Database: Neon Postgres (free), `DATABASE_URL` must start with `postgresql+psycopg2://`.
* Vector DB: Qdrant Cloud. LLM: Groq.

## Installation
1. Clone the repository:
```bash
git clone https://github.com/bennasser-eng/AgriGuard-RAG.git
cd AgriGuard-RAG
```
2. Set up the virtual environment & install dependencies:
```bash
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
```
3. Create a `.env` file (never commit it):
```
GROQ_API_KEY=...
QDRANT_URL=...
QDRANT_API_KEY=...
DATABASE_URL=postgresql+psycopg2://...
SECRET_KEY=...
```

## Usage
### Run the backend
```bash
uvicorn backend.main:app --reload --port 8000
```
### Run the frontend
```bash
cd frontend
npm run dev
```

## Roadmap & Next Steps
* [x] Phase 1: Data Preparation & JSON Document Structuring
* [x] Phase 2.1: Intent Router
* [x] Phase 2.2: Qdrant Indexing & Dual-Embedding Ingestion
* [x] Phase 2.3: Hybrid Search Engine API Integration
* [x] Phase 3: Reasoning Agent for Complex Queries
* [x] Phase 4: Auth, History, Streaming, Deployment (Vercel + Render + Neon)
* [ ] Phase 5: RAG Evaluation Framework
* [ ] Phase 6: Multi-domain multi-RAG (medical, legal)
* [ ] Phase 7: Regulatory Guardrails & Evaluation (Ragas)


# Generer le graph via LangGraph
python -c "from src.orchestrator import Orchestrator; open('graph_complet.png','wb').write(Orchestrator().graph.get_graph(xray=True).draw_mermaid_png())"
