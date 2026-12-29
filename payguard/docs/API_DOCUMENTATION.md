# PayGuard AI — API Documentation

Interactive OpenAPI/Swagger documentation is served live at `http://localhost:8000/docs`.

## Core Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Service status & active backend modes (DB, Redis, Neo4j, RAG, LLM) |
| `POST` | `/api/auth/login` | Exchange username/password for HS256 JWT |
| `GET` | `/api/auth/me` | Inspect current authenticated or demo analyst session |
| `POST` | `/api/transactions/predict` | Single-transaction fraud prediction + SHAP + persistence + WS broadcast |
| `POST` | `/api/transactions/batch-predict` | Batch scoring (up to 200 tx) |
| `POST` | `/api/transactions/simulate` | Generate & stream a synthetic demo tx (`random`, `low`, `high`, `ring`) |
| `GET` | `/api/transactions` | Search, filter, sort, paginate transactions |
| `GET` | `/api/transactions/{id}` | Full transaction detail + lazy-computed SHAP + linked investigations |
| `POST` | `/api/investigations` | Execute full 5-agent LangGraph investigation workflow |
| `GET` | `/api/investigations` | List persisted investigations |
| `GET` | `/api/investigations/{id}` | Full investigation record, findings, report, citations & graph data |
| `GET` | `/api/investigations/{id}/trace` | Step-by-step agent execution trace |
| `POST` | `/api/investigations/{id}/review` | Submit human-in-the-loop analyst decision (audited) |
| `GET` | `/api/models` | List registered model versions |
| `GET` | `/api/models/evaluation` | Full ROC/PR curves, threshold sweeps, SHAP summaries, learning curves |
| `GET` | `/api/models/metrics` | Compact comparison metrics |
| `GET` | `/api/knowledge/search?q=...` | Semantic FAISS RAG search + optional grounded synthesis |
| `GET` | `/api/knowledge/documents` | Knowledge base corpus catalog |
| `GET` | `/api/knowledge/evaluation?k=4` | Recall@K, Precision@K, MRR, and latency benchmark |
| `GET` | `/api/graph/entity/{id}` | Ego-subgraph or `clusters` overview |
| `GET` | `/api/graph/clusters` | Top shared Device / IP / Merchant hubs |
| `GET` | `/api/graph/stats` | Node/edge counts by type |
| `GET` | `/api/dashboard/summary` | KPIs, volume timeline, risk distribution, recent suspicious tx |
| `GET` | `/api/audit-logs` | Immutable analyst & system audit events |
| `WS` | `/api/ws/live` | Real-time prediction & investigation completion stream |

## Example Requests

```bash
# Score a transaction with SHAP explanation
curl -X POST http://127.0.0.1:8000/api/transactions/predict \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "CUST_0042",
    "merchant_category": "crypto",
    "amount": 1850,
    "is_online": 1,
    "device_consistency": 0,
    "geo_distance_km": 1450,
    "tx_frequency_24h": 7,
    "time_since_prev_tx_min": 2.5,
    "customer_avg_amount": 110
  }'

# Launch a LangGraph 5-agent investigation
curl -X POST http://127.0.0.1:8000/api/investigations \
  -H "Content-Type: application/json" \
  -d '{"transaction_id": "TXN_017999", "deep_investigation": true}'
```
