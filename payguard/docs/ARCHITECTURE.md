# PayGuard AI — System Architecture

## High-Level Architecture

```mermaid
flowchart LR
    UI["React + TypeScript Dashboard (6 Pages)"] -->|REST + JWT| API["FastAPI Backend"]
    UI <-->|WebSocket /api/ws/live| API

    API --> ML["ML Inference Engine (XGB / RF / LR / PyTorch)"]
    ML --> SHAP["SHAP / Integrated Gradients"]

    API --> LG["LangGraph 5-Agent Orchestrator"]
    LG --> A1["Agent 1: Transaction Investigator"]
    LG --> A2["Agent 2: Knowledge Retrieval (RAG)"]
    LG --> A3["Agent 3: Graph Investigation"]
    LG --> A4["Agent 4: Risk Analysis"]
    LG --> A5["Agent 5: Report Generation"]

    A2 --> RAG["FAISS IndexFlatIP + MiniLM-L6-v2"]
    A3 --> KG["Neo4j (Cypher) / NetworkX Mirror"]
    A1 -.->|Optional| LLM["Google Gemini API / Deterministic Fallback"]
    A5 -.->|Optional| LLM

    API --> DB["PostgreSQL / SQLite Fallback (SQLAlchemy)"]
    API --> CACHE["Redis / In-Memory TTL Cache"]
```

## LangGraph Investigation Workflow

```mermaid
stateDiagram-v2
    [*] --> transaction_investigator
    transaction_investigator --> transaction_investigator: transient error (retry <= 2)
    transaction_investigator --> knowledge_retrieval_agent: normal / deep triage
    transaction_investigator --> report_generation_agent: non-deep low-risk fast track
    knowledge_retrieval_agent --> graph_investigation_agent
    graph_investigation_agent --> risk_analysis_agent
    risk_analysis_agent --> report_generation_agent
    report_generation_agent --> [*]: Human Review Checkpoint
```

## Knowledge Graph Schema

**Node Types:** `Customer`, `Transaction`, `Merchant`, `PaymentCard`, `Device`, `IPAddress`

**Relationships:**
- `(Customer)-[:INITIATED]->(Transaction)`
- `(Transaction)-[:PAID_AT]->(Merchant)`
- `(Transaction)-[:USED_CARD]->(PaymentCard)`
- `(Transaction)-[:USED_DEVICE]->(Device)`
- `(Transaction)-[:ORIGINATED_FROM]->(IPAddress)`

## Graceful Local Fallback Strategy

Every external dependency is detected at startup and surfaced verbatim via `/api/health` and the sidebar status panel:

| Service | Live Mode | Automatic Local Fallback |
| --- | --- | --- |
| Relational DB | `postgresql_live` | `sqlite_local_fallback` (`data/payguard.db`) |
| Cache | `redis_live` | `in_memory_fallback` (TTL dict) |
| Knowledge Graph | `neo4j_live` (Cypher) | `networkx_local_fallback` (identical topology) |
| RAG Embeddings | `sentence_transformers (all-MiniLM-L6-v2)` + `faiss_index_flat_ip` | `tfidf_fallback` |
| LLM Provider | `gemini (gemini-2.0-flash)` | `deterministic_fallback` (never misrepresented as LLM) |
