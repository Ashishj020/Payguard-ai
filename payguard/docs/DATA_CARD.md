# PayGuard AI — Data Card

## Dataset Identity
- **Name:** PayGuard AI Synthetic Payment Transactions
- **Label:** `is_synthetic = true` (**100% synthetic, zero real customer or cardholder PII**)
- **Generator:** `backend/app/ml/data_generator.py` (`seed=42`)
- **Saved Path:** `data/raw/transactions_synthetic.csv` + `data/sample/demo_transactions.csv` (final 120 rows for streaming demos)

## Summary Statistics
- **Total Transactions:** `18,000`
- **Time Span:** `2026-11-28` to `2026-12-27` (30 days, strictly chronological)
- **Entities:** `750` customers, `160` merchants across `12` categories, `2,081` devices, `3,467` IP addresses
- **Fraud Count / Rate:** `608` fraud (`3.38%`) vs. `17,392` legitimate (`96.62%`)

## Scenario Distribution
| Scenario | Count | Key Characteristics |
| --- | ---: | --- |
| `legitimate` | 17,392 | Normal spend baselines, occasional travel, holiday spikes (3.5%), benign family/office shared devices (8%) & shared IPs (14%) |
| `account_takeover` | 180 | Unseen device, large geo jump, high-risk MCC, odd local hours, high spend ratio |
| `cnp_cashout` | 173 | Online card-not-present high-value orders in crypto/gift cards/electronics/jewelry/wire |
| `fraud_ring` | 131 | 4–6 accounts sharing `DEV_RING_*` / `198.51.100.*` infrastructure targeting cash-out merchants |
| `velocity_burst` | 124 | High 24h velocity (`>= 5`), short inter-transaction gap (`< 9 min`), often bot/shared IP |

## Intentional Missingness (Testing Cleaning Pipeline)
- `time_since_prev_tx_min`: `181` missing (~1.0%) — median-imputed strictly from training split.
- `geo_distance_km`: `205` missing (~1.1%) — median-imputed strictly from training split.

## Leakage Prevention
1. **Chronological Split:** First 65% train (`11,700`), next 15% validation (`2,700`), final 20% test (`3,600`).
2. **Causal Feature Generation:** Customer average/std spend, 24h velocity, prior account counts on IP/device are computed strictly from *preceding* transactions.
3. **Train-Only Preprocessing:** `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, and smoothed target encoding (`merchant_category_risk`) are fit solely on the training split.
