# Account Takeover (ATO) Fraud Patterns and Controls

Source: PayGuard AI Curated Knowledge Base (synthesized from OWASP Automated Threat Handbook, NIST SP 800-63B concepts, and public payment security advisories).

## Definition
Account Takeover (ATO) occurs when an unauthorized actor gains access to a legitimate customer's payment account through credential stuffing, phishing, malware, SIM swapping, or session hijacking.

## Typical ATO Kill Chain
1. **Initial Access**: Automated login attempts using leaked username/password pairs from unrelated data breaches, often routed through botnets or rotating proxy pools.
2. **Reconnaissance & Account Modification**: Shortly after login, the attacker checks account balance, stored payment instruments, and optionally modifies email, phone number, or shipping address to suppress alerts.
3. **Monetization**: Rapid initiation of peer-to-peer transfers, high-value card-not-present orders, or digital wallet withdrawals. Time between account login and high-value purchase is often under 10 minutes.

## Behavioral Signals Associated with ATO
- Login and transaction originating from a previously unseen device fingerprint (`device_consistency = 0`).
- Simultaneous geographic jump inconsistent with physical travel speed (e.g., New York to Frankfurt within 30 minutes).
- Unusual local transaction hour relative to the customer's typical activity profile (e.g., 02:00-04:59 local time).
- Rapid burst in transaction frequency following a long period of account dormancy.
- High spending deviation combined with an elevated amount-to-baseline ratio.

## Differentiating ATO from Legitimate Travel
Legitimate travelers often continue using their primary mobile device, maintain consistent shopping categories, and make predictable travel-related purchases (airlines, hotels, rideshare, dining) prior to discretionary spending. Unfamiliar devices combined with immediate high-liquidation merchant categories carry substantially higher ATO risk.

## Recommended Controls (Human-Reviewed)
- Trigger step-up authentication (MFA / biometric challenge) rather than silent hard blocks when confidence is moderate.
- Initiate out-of-band customer confirmation for sudden profile or device changes preceding high-value transfers.
- Preserve session telemetry, device ID, and IP metadata for dispute resolution and law enforcement review if confirmed.
