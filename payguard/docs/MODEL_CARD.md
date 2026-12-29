# PayGuard AI — Model Card

## Model Overview
- **Version:** `v1.0.0`
- **Task:** Binary payment transaction fraud probability estimation & 0–100 risk scoring.
- **Primary Selected Model:** `xgboost` (selected by highest held-out test PR-AUC = `0.9887`).
- **Companion Models:** `random_forest` (`0.9756`), `pytorch_nn` (`0.9593`), `logistic_regression` (`0.9021`).
- **Framework Stack:** Scikit-learn 1.6+, XGBoost, PyTorch (CPU), Imbalanced-learn, SHAP.

## Intended Use & Out-of-Scope Use
- **Intended:** Portfolio demonstration, fraud analyst decision-support prototyping, explainable risk ranking, and human-in-the-loop investigation triage.
- **Out-of-Scope:** Production card-authorization decisions without retraining on real, institution-specific labeled data; autonomous account freezing, transaction blocking, or accusing customers.

## Features (20 numeric + 1 one-hot categorical)
- Transaction attributes: `amount`, `log_amount`, `is_online`, `merchant_category`, `merchant_category_risk` (train-only smoothed target encoding).
- Temporal features: `hour_sin`, `hour_cos`, `day_of_week`, `is_weekend`, `is_night`.
- Velocity & behavioral deviations: `tx_frequency_24h`, `time_since_prev_tx_min`, `geo_distance_km`, `customer_avg_amount`, `amount_to_avg_ratio`, `spending_deviation_zscore`, `is_velocity_burst`.
- Identity & causal network signals: `device_consistency`, `ip_account_count_prior`, `device_account_count_prior`, `cnp_x_new_device`.

## Held-Out Chronological Test Metrics (n = 3,600, 116 fraud)
| Model | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | FNR | Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.90 | 0.7153 | 0.8879 | 0.7923 | 0.9930 | 0.9021 | 1.18% | 11.21% | 0.0002 ms/tx |
| Random Forest | 0.58 | 0.9298 | 0.9138 | 0.9217 | 0.9989 | 0.9756 | 0.23% | 8.62% | 0.0107 ms/tx |
| XGBoost | 0.80 | 0.9328 | 0.9569 | 0.9447 | 0.9996 | 0.9887 | 0.23% | 4.31% | 0.0006 ms/tx |
| PyTorch MLP | 0.79 | 0.8504 | 0.9310 | 0.8889 | 0.9968 | 0.9593 | 0.55% | 6.90% | 0.0007 ms/tx |

## Known Limitations
1. Trained strictly on **synthetic data** — real-world fraud exhibits adversarial drift, delayed chargeback labels, and substantially lower base rates (often 0.1%–0.5%).
2. Class-weighted loss can shift probability calibration; optimal thresholds (`0.58–0.90`) are tuned on the validation set.
3. Shared device/IP signals can trigger false positives for families, dorms, corporate offices, and CGNAT cellular users.
