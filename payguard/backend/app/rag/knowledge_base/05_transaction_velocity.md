# Transaction Velocity and Temporal Anomaly Analysis

Source: PayGuard AI Curated Knowledge Base (standard payment risk engineering reference).

## What Is Transaction Velocity?
Transaction velocity measures the rate and volume of financial events linked to a single entity—customer, payment card, device, IP address, or merchant—within rolling time windows (e.g., 5 minutes, 1 hour, 24 hours).

## Velocity Attack Patterns
1. **Card-Testing Burst**: 5 to 20+ authorization attempts per hour, frequently of small or escalating amounts, testing card validity or merchant AVS/CVV enforcement.
2. **Cash-Out Sprint**: 2 to 5 high-value transactions executed inside 10 minutes across multiple merchants before an issuer fraud rule or cardholder SMS alert halts the card.
3. **Smurfing / Structuring**: Splitting a large unauthorized transfer into several smaller transactions positioned just below static manual review thresholds (e.g., multiple $490 or $980 charges instead of $3,000).
4. **Cross-Entity Velocity**: Low per-customer velocity masking high velocity on a single shared device ID or IP address rotating across many compromised accounts.

## Key Engineered Features
- `tx_frequency_24h`: Count of transactions initiated by the account in the trailing 24 hours.
- `time_since_prev_tx_min`: Minutes elapsed since the preceding transaction. Values under 3 minutes combined with high distance or new device are strongly indicative of automated or compromised behavior.
- `amount_to_avg_ratio`: Current amount divided by the customer's rolling historical average. Ratios above 4.0 merit closer inspection.
- `spending_deviation_zscore`: Standardized deviation from customer spend history: `(amount - mean) / std`. Values above 3.0 represent tail behavior.

## False Positive Considerations
High velocity alone occurs naturally during legitimate events: grocery plus gas plus pharmacy stops, back-to-back concert ticket purchases, split restaurant bills, travel bookings, or corporate procurement cards. Always pair velocity features with merchant diversity, amount deviation, and device consistency.
