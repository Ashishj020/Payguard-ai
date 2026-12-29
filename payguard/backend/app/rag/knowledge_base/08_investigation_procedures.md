# Financial Fraud Investigation Procedures and Escalation SOP

Source: PayGuard AI Curated Knowledge Base (standard L1/L2 payment fraud analyst playbook).

## Structured 5-Stage Investigation Workflow
1. **Triage & Transaction Profiling**: Inspect transaction amount, timestamp, merchant category, channel (online vs. card-present), velocity, geographic distance, and model risk score. Note which attributes deviate most from the customer's baseline.
2. **Explainability Review (SHAP)**: Examine both positive (risk-increasing) and negative (risk-decreasing / reassuring) SHAP feature contributions to ensure the model is flagging meaningful financial signals rather than spurious artifacts.
3. **Policy & Typology Retrieval (RAG)**: Match observed anomalies against documented fraud typologies (ATO, CNP, card testing, merchant collusion) and note citations supporting or contradicting each hypothesis.
4. **Entity & Network Analysis (Knowledge Graph)**: Query customer, card, merchant, device, and IP relationships to identify coordinated multi-account clusters, shared infrastructure, or repeated suspicious merchant exposure. Remember that NAT IPs and household devices produce benign sharing.
5. **Evidence Synthesis & Human Review Recommendation**: Weigh **supporting** and **contradicting** evidence side-by-side, state residual uncertainty explicitly, and emit a structured disposition recommendation for a human analyst.

## Recommended Disposition Tiers
- **Low Risk (Score 0–29)**: Allow / standard passive monitoring. No manual intervention required.
- **Medium Risk (Score 30–59)**: Monitor closely or request lightweight step-up verification if policy thresholds apply. Queue for async analyst review only if corroborated by graph signals.
- **High Risk (Score 60–79)**: Require **Human Analyst Review (L2)**. Consider customer out-of-band confirmation before authorizing settlement or releasing digital goods.
- **Critical Risk (Score 80–100)**: Priority **Human Escalation**. Preserve complete graph, SHAP, and audit trace evidence for potential dispute mitigation or compliance review. Final account action must be performed by an authorized human specialist.

## Documentation Quality Standards
Every investigation report must contain:
- Executive summary and final risk assessment with calibrated confidence.
- Explicit breakdown of supporting vs. contradicting evidence.
- Cited policy/typology references with document sources.
- Knowledge graph observations (clearly distinguishing investigative signals from proof).
- Clear human-review recommendation and next steps.
