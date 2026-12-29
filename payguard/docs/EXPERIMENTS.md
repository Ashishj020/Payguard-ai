# PayGuard AI — Experiments Log

All experiments are fully reproducible via:

```bash
python scripts/train_models.py
```

Seed: `42` | Chronological Split: `11,700` train / `2,700` validation / `3,600` test | Version: `v1.0.0`.

## Experiment 1 — Baseline Model Comparison (Class-Weighted / Imbalance-Aware)
| Model | Train Time (s) | Default θ=0.50 F1 | Tuned θ (Val) | Tuned F1 | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression (`C=0.8`, `balanced`) | 0.068 | 0.6667 | 0.90 | 0.7923 | 0.9021 | 0.9930 |
| Random Forest (`220` trees, `depth=12`) | 0.978 | 0.9145 | 0.58 | 0.9217 | 0.9756 | 0.9989 |
| **XGBoost** (`scale_pos_weight`, early stopping) | 0.314 | 0.9127 | 0.80 | **0.9447** | **0.9887** | **0.9996** |
| PyTorch MLP (`128-64-32-1`, `AdamW`, 28 epochs) | 14.927 | 0.8385 | 0.79 | 0.8889 | 0.9593 | 0.9968 |

## Experiment 2 — SMOTE Resampling Ablation (Logistic Regression)
- Resampling strategy: `SMOTE(sampling_strategy=0.25)` expanding training set to `14,107` rows.
- Result at `θ=0.50`: `PR-AUC = 0.9121` (+0.0100 over class-weighted LR), `ROC-AUC = 0.9925`, `F1 = 0.7766` (P=`0.6752`, R=`0.9138`, TN=`3,433`, FP=`51`, FN=`10`, TP=`106`).
- Takeaway: SMOTE substantially lifted precision at `θ=0.50` (`0.5166` → `0.6752`), while non-linear gradient boosting (`XGBoost`) remained decisively stronger overall on interaction signals (`cnp_x_new_device`, velocity bursts, shared infrastructure).

## Experiment 3 — RAG Embedding & Retrieval Evaluation
- Corpus: `8` curated Markdown documents chunked into `29` overlapping passages.
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (384-d, L2-normalized) stored in `FAISS IndexFlatIP`.
- Benchmark: `10` domain-specific queries covering card testing, ATO, CNP, responsible AI, velocity features, shared devices/IPs, merchant risk, SOPs, PCI/prompt injection, and friendly fraud.
- Measured results at `K=4`: **`Recall@4 = 0.950`**, **`Precision@4 = 0.800`**, **`MRR = 1.000`**.
