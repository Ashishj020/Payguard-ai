# PayGuard AI — Evaluation Report

## 1. Machine Learning Evaluation (`v1.0.0`, Test n = 3,600)

Confusion matrices at validation-tuned F1-optimal thresholds:

| Model | TN | FP | FN | TP | Precision | Recall | F1 | FPR | FNR | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost** (θ=0.80) | 3476 | 8 | 5 | 111 | 0.9328 | 0.9569 | 0.9447 | 0.23% | 4.31% | 0.9887 | 0.9996 |
| Random Forest (θ=0.58) | 3476 | 8 | 10 | 106 | 0.9298 | 0.9138 | 0.9217 | 0.23% | 8.62% | 0.9756 | 0.9989 |
| PyTorch MLP (θ=0.79) | 3465 | 19 | 8 | 108 | 0.8504 | 0.9310 | 0.8889 | 0.55% | 6.90% | 0.9593 | 0.9968 |
| Logistic Regression (θ=0.90) | 3443 | 41 | 13 | 103 | 0.7153 | 0.8879 | 0.7923 | 1.18% | 11.21% | 0.9021 | 0.9930 |

## 2. Inference Latency (Batch Median)
- Logistic Regression: `0.0002 ms/tx`
- XGBoost: `0.0006 ms/tx`
- PyTorch MLP (CPU): `0.0007 ms/tx`
- Random Forest: `0.0107 ms/tx`

## 3. RAG Evaluation (`K=4`, `FAISS IndexFlatIP` + `all-MiniLM-L6-v2`)
- **Recall@4:** `0.950`
- **Precision@4:** `0.800`
- **MRR:** `1.000`
- Live latency and per-query breakdowns are viewable interactively in the **RAG Evaluation** dashboard tab.

## 4. Automated Test Verification
Executed via `pytest backend/tests -v`:
- **9 passed, 0 failed** (ML preprocessing, leakage prevention, 4-model inference + SHAP, RAG + citations + metrics, prompt-injection sanitization, graph cluster detection, LangGraph 5-agent workflow, conditional retry/routing bounds, FastAPI REST endpoints, auth, DB persistence, WebSocket ping/pong).

## 5. Honest Limitations
- Synthetic metrics tend to be higher than noisy real-world production streams; do not cite these scores as representative of live card-network fraud rates.
- Live `GEMINI_API_KEY`, PostgreSQL, Redis, and Neo4j services were not active in the local dev machine during evaluation, so runtime verification exercised `deterministic_fallback`, `sqlite_local_fallback`, `in_memory_fallback`, and `networkx_local_fallback` alongside full integration code paths ready for Docker Compose.
