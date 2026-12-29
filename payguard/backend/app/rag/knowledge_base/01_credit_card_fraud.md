# Credit Card Fraud Typologies and Detection Signals

Source: PayGuard AI Curated Knowledge Base (synthesized from public industry guidance including FFIEC Authentication & Access to Financial Institution Services, PCI SSC guidance, and standard payment risk literature).

## Overview of Payment Card Fraud
Payment card fraud encompasses unauthorized transactions conducted using stolen, cloned, synthetic, or compromised card credentials. Modern fraud operations frequently combine automated credential testing with social engineering and mule cash-out networks.

## Key Typologies
1. **Card-Testing (Micro-Authorization Probing)**: Fraudsters submit rapid sequences of small-dollar authorizations ($0.50 to $5.00) against low-friction online merchants to verify whether stolen PAN/CVV/expiry tuples remain active. Once validated, high-value purchases occur within minutes.
2. **Stolen Card / High-Value Cash-Out**: Immediate purchase of liquid, easily resold items such as gift cards, consumer electronics, jewelry, luxury apparel, or digital goods. Spending amount typically exceeds the cardholder's 30-day average by 3x to 15x.
3. **Counterfeit / BIN Attack**: Automated generation of sequential card numbers sharing the same Bank Identification Number (BIN), identifiable through clustered declines across a narrow time window and shared IP subnets.
4. **Friendly Fraud (First-Party Chargeback Abuse)**: The legitimate cardholder authorizes a transaction and later disputes it claiming non-receipt or non-authorization. Unlike third-party fraud, device fingerprint, shipping address, and IP geolocation typically match customer history.

## Primary Investigative Indicators
- Sudden spending deviation exceeding 3 standard deviations above the cardholder baseline.
- Rapid successive transactions within under 5 minutes across distinct merchant categories.
- Card-present or online authorization occurring hundreds of kilometers from the prior confirmed location (impossible travel).
- First-time purchase in high-liquidation merchant categories (crypto exchanges, wire transfer, gift cards, electronics).
- Multiple payment cards tested from a single browser fingerprint or residential proxy IP.

## Analyst Handling Guidance
A single anomalous indicator (such as a large electronics purchase during holidays) does not prove fraud. Analysts must corroborate model risk scores against customer historical patterns, shipping/billing consistency, device trust signals, and 3DS authentication outcomes before escalating or requesting step-up verification.
