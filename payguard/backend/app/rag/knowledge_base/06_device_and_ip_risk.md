# Device Intelligence, IP Risk, and Shared-Entity Signals

Source: PayGuard AI Curated Knowledge Base (standard graph analytics & identity risk reference).

## Entity Resolution in Payment Networks
Fraud rings rarely operate from completely unique infrastructure for every victim. Reusing emulators, headless browsers, anti-detect profiles, VPN endpoints, or mule smartphones leaves structural links connecting seemingly unrelated customer accounts, cards, devices, and IP addresses.

## Key Graph & Telemetry Signals
1. **Shared Device Across Multiple Accounts**: When a single `Device` node connects to 3 or more distinct `Customer` nodes over a short period, it may represent a fraud ring, credential-stuffing rig, or compromised mule workstation.
2. **Shared IP Address / Proxy Concentration**: Multiple accounts transacting from the same `IPAddress` node within a tight window indicates coordinated automation, a residential proxy exit, or a card-testing script.
3. **Rapid Device Turnover**: A customer switching devices immediately before an unusually large CNP transaction signals potential Account Takeover.
4. **Merchant Fan-In Through Shared Infrastructure**: Multiple distinct customer accounts routed through the same device or IP paying the same high-risk merchant strongly warrants coordinated ring investigation.

## CRITICAL Caveat: Investigative Signals Are Not Proof of Fraud
Shared devices and shared IPs occur **frequently** among legitimate users:
- Households sharing a home Wi-Fi router, family tablet, or laptop.
- University dormitories, corporate offices, airports, cafes, and hotel networks behind NAT (Network Address Translation).
- Mobile carrier-grade NAT (CGNAT) assigning the same public IPv4 address to hundreds of cellular subscribers simultaneously.
- Privacy-conscious customers using commercial VPNs.

Graph analysts must therefore combine shared-infrastructure counts with temporal proximity, spending anomalies, card decline history, and merchant risk profiles. Never treat a shared IP or shared device alone as definitive evidence of fraud.
