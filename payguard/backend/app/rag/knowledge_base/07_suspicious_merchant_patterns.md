# Suspicious Merchant Patterns and Collusion Risk

Source: PayGuard AI Curated Knowledge Base (synthesized from card-network merchant monitoring program concepts and public AML/fraud typologies).

## High-Risk Merchant Categories
Different Merchant Category Codes (MCCs) exhibit substantially different inherent fraud and chargeback profiles:
- **Higher Inherent Risk**: Cryptocurrency exchanges, wire transfers / money transmitters, digital gift cards, prepaid reloads, consumer electronics, luxury jewelry, online gaming credits.
- **Moderate Risk**: Travel & airlines (delayed fulfillment, high ticket), apparel e-commerce, digital subscriptions.
- **Lower Inherent Risk**: Recurring utilities, supermarkets/groceries, pharmacies, local transit, regulated insurance payments.

## Merchant-Level Red Flags
1. **Unusual High-Risk Concentration**: A merchant suddenly attracting bursts of transactions from accounts sharing identical devices or IPs.
2. **Bust-Out / Collusive Merchant Ring**: Synthetic or compromised merchants created solely to cash out stolen cards before chargebacks settle, showing abnormally high average ticket sizes and steep fraud rates.
3. **Card-Testing Magnet**: Merchants lacking CAPTCHA, velocity limits, or 3DS enforcement inadvertently become testing grounds for fraudsters probing stolen card lists.
4. **Round-Dollar High-Value Spikes**: Clusters of identical round amounts (e.g., $500.00, $1,000.00, $1,500.00) concentrated within a narrow time window.

## Investigation Best Practices
When inspecting a suspicious merchant cluster in the knowledge graph:
- Compare the merchant's fraud/flag rate against its category peer baseline.
- Inspect whether flagged customers are genuinely distinct individuals sharing only a public Wi-Fi IP or whether they share rare device fingerprints and burst timestamps.
- Document whether the merchant appears to be a *victim* (card-testing target needing rate limits/3DS) versus a potentially *collusive* cash-out endpoint.
