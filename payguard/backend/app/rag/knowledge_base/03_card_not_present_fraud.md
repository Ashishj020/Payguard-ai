# Card-Not-Present (CNP) Fraud and Digital Channel Risk

Source: PayGuard AI Curated Knowledge Base (synthesized from public EMVCo 3DS concepts, PCI DSS guidance, and Federal Reserve Payments Study background).

## Why CNP Fraud Represents Elevated Risk
In card-not-present (CNP) transactions—e-commerce, mobile apps, digital subscriptions, and phone orders—the physical EMV chip cannot be cryptographically verified. Consequently, attackers who acquire card details online can transact globally without possessing the physical card.

## Common CNP Fraud Vectors
1. **Digital Goods & Instant Fulfillment**: Gaming credits, software keys, gift cards, and crypto on-ramps settle immediately, leaving little window for fulfillment interception.
2. **Express Checkout Exploitation**: High-value guest checkouts bypassing established account history and saved device trust cookies.
3. **Billing vs. Shipping Mismatch**: High-value electronics shipped to freight forwarders, vacant addresses, or commercial parcel lockers while billing addresses reside in different jurisdictions.
4. **Nighttime Automated Orders**: E-commerce fraud spikes during off-peak overnight hours when manual review queues are thinner and legitimate cardholders are asleep.

## Strong Risk Signals in CNP Flows
- `is_online` / CNP flag paired with a new device and high transaction value.
- Elevated merchant category baseline risk (e.g., `crypto`, `gift_cards`, `wire_transfer`, `electronics`, `jewelry`).
- Short inter-transaction interval indicating scripted checkout automation.
- Cross-border IP mismatch or VPN/proxy exit node inconsistent with historical billing country.

## Mitigating False Positives
Legitimate cross-border digital purchases, expatriates using corporate VPNs, and holiday gift shoppers frequently mimic CNP risk profiles. Combining CNP context with customer-level spending z-scores, device tenure, and 3DS/AVS/CVV outcomes keeps false positive rates manageable while preserving high recall on genuine attacks.
