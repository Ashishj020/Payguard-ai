# PayGuard AI — Enterprise Fraud Intelligence & Multi-Agent Investigation Platform

PayGuard AI is a full-stack, portfolio-grade financial fraud detection and investigation platform built to demonstrate production-oriented Machine Learning, Explainable AI (SHAP), Agentic AI (LangGraph), Retrieval-Augmented Generation (FAISS + Sentence Transformers), Knowledge Graphs (Neo4j / Cypher), and real-time monitoring (FastAPI + WebSockets + React/TypeScript).

> **Important Transparency Notice:**
> - Training and demo transactions use a **reproducible synthetic dataset** (`is_synthetic=True`, seed `42`) explicitly modeled with realistic class imbalance (3.38%), missingness, benign shared household/office IPs, and 4 fraud typologies.
> - **Human-in-the-loop guardrail:** PayGuard AI is strictly a **decision-support platform**. It never autonomously blocks transactions, freezes accounts, or accuses customers of fraud.
> - When optional external services (`GEMINI_API_KEY`, PostgreSQL, Redis, Neo4j) are not running locally, the app automatically switches to clearly labeled local fallbacks (`deterministic_fallback`, SQLite, in-memory TTL cache, NetworkX graph mirror) so everything runs end-to-end out of the box.

## Key Capabilities

| Layer | Implementation |
| --- | --- |
| **Machine Learning** | Logistic Regression, Random Forest, XGBoost, and PyTorch MLP (`128-64-32-1`, SiLU + BatchNorm + Dropout) with chronological 65/15/20 leakage-free split + SMOTE ablation |
| **Explainable AI** | Real `shap.TreeExplainer` (XGBoost/RF), `shap.LinearExplainer` (LogReg), and PyTorch Integrated Gradients — both local per-transaction waterfalls and global beeswarm plots |
| **Agentic AI (LangGraph)** | 5-agent `StateGraph` (`Transaction Investigator` → `Knowledge Retrieval` → `Graph Investigation` → `Risk Analysis` → `Report Generation`) with typed state, conditional retry/routing, execution traces, and human review checkpoints |
| **RAG Pipeline** | 8 curated fraud/security/SOP documents → chunked → `sentence-transformers/all-MiniLM-L6-v2` (384-d) → `FAISS IndexFlatIP`, evaluated with `Recall@4=0.950`, `Precision@4=0.800`, `MRR=1.000` |
| **Knowledge Graph** | Neo4j Cypher schema (`Customer`, `Transaction`, `Merchant`, `PaymentCard`, `Device`, `IPAddress` and 5 relationship types) + NetworkX local mirror for shared-device/IP cluster discovery |
| **Backend API** | FastAPI, SQLAlchemy 2.0 (PostgreSQL / SQLite fallback), Redis cache fallback, Argon2 + HS256 JWT auth, rate limiting, audit logging, prompt-injection sanitization, WebSocket `/api/ws/live` |
| **Frontend Dashboard** | React 18, TypeScript, Vite, Tailwind CSS, Recharts, Lucide React — dark-navy fintech UI with 6 complete pages |

## Quick Start (Local)

```bash
# 1. Install backend dependencies (CPU-only PyTorch recommended for lightweight setup)
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r backend/requirements.txt

# 2. Configure environment (optional — works without GEMINI_API_KEY)
cp .env.example .env

# 3. Train all 4 models & compute real SHAP summaries (~20 seconds)
python scripts/train_models.py

# 4. Build FAISS RAG index, seed DB, hydrate graph, and run 2 sample investigations
python scripts/bootstrap.py

# 5. Start FastAPI backend (http://localhost:8000, docs at /docs)
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

# 6. In a second terminal, start React dashboard (http://localhost:5173)
cd frontend
npm install
npm run dev
```

Demo analyst login (optional in default `AUTH_REQUIRED=false` demo mode; required when `AUTH_REQUIRED=true`):
- **Analyst:** `analyst` / `payguard-analyst`
- **Admin:** `admin` / `payguard-admin`

## Quick Start (Docker Compose — Full PostgreSQL + Redis + Neo4j Stack)

```bash
docker compose up --build
```

Services:
- Frontend: http://localhost:5173
- Backend API & OpenAPI Docs: http://localhost:8000/docs
- Neo4j Browser: http://localhost:7474
- PostgreSQL: `localhost:5432` | Redis: `localhost:6379`

## Snapshot of Verified Test Set Results (Synthetic Holdout, n = 3,600)

| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall | Opt Threshold | Latency (ms/tx) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost (Best)** | **0.9887** | **0.9996** | **0.9447** | **0.9328** | **0.9569** | 0.80 | 0.0006 |
| Random Forest | 0.9756 | 0.9989 | 0.9217 | 0.9298 | 0.9138 | 0.58 | 0.0107 |
| PyTorch MLP | 0.9593 | 0.9968 | 0.8889 | 0.8504 | 0.9310 | 0.79 | 0.0007 |
| Logistic Regression | 0.9021 | 0.9930 | 0.7923 | 0.7153 | 0.8879 | 0.90 | 0.0002 |

## Documentation Index

- [ARCHITECTURE.md](docs/ARCHITECTURE.md) — System design, LangGraph flow, Neo4j schema, fallback architecture
- [MODEL_CARD.md](docs/MODEL_CARD.md) — Intended use, architecture, metrics, ethical guardrails, limitations
- [DATA_CARD.md](docs/DATA_CARD.md) — Synthetic dataset design, fraud scenarios, missingness, leakage controls
- [EXPERIMENTS.md](docs/EXPERIMENTS.md) — Training runs, SMOTE ablation, threshold tuning, reproducibility
- [EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md) — ML & RAG quantitative evaluation results
- [API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md) — REST & WebSocket endpoint reference with curl examples
- [SECURITY.md](docs/SECURITY.md) — Auth, rate limiting, audit logs, prompt-injection defense, responsible AI
