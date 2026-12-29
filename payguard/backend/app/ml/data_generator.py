from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

MERCHANT_CATEGORIES = [
    "grocery",
    "dining",
    "utilities",
    "pharmacy",
    "retail",
    "apparel",
    "travel",
    "electronics",
    "jewelry",
    "gift_cards",
    "crypto",
    "wire_transfer",
]

CATEGORY_PARAMS: Dict[str, Dict[str, float]] = {
    "grocery": {"mean": 68, "std": 35, "base_risk": 0.008, "online_prob": 0.18},
    "dining": {"mean": 48, "std": 30, "base_risk": 0.009, "online_prob": 0.25},
    "utilities": {"mean": 120, "std": 55, "base_risk": 0.005, "online_prob": 0.88},
    "pharmacy": {"mean": 42, "std": 28, "base_risk": 0.007, "online_prob": 0.20},
    "retail": {"mean": 95, "std": 70, "base_risk": 0.015, "online_prob": 0.50},
    "apparel": {"mean": 115, "std": 80, "base_risk": 0.018, "online_prob": 0.65},
    "travel": {"mean": 340, "std": 240, "base_risk": 0.025, "online_prob": 0.85},
    "electronics": {"mean": 420, "std": 300, "base_risk": 0.055, "online_prob": 0.78},
    "jewelry": {"mean": 510, "std": 360, "base_risk": 0.062, "online_prob": 0.62},
    "gift_cards": {"mean": 180, "std": 140, "base_risk": 0.085, "online_prob": 0.88},
    "crypto": {"mean": 460, "std": 380, "base_risk": 0.095, "online_prob": 0.99},
    "wire_transfer": {"mean": 620, "std": 450, "base_risk": 0.090, "online_prob": 0.95},
}

CITIES = [
    ("New York", 40.7128, -74.0060),
    ("San Francisco", 37.7749, -122.4194),
    ("Chicago", 41.8781, -87.6298),
    ("Austin", 30.2672, -97.7431),
    ("Miami", 25.7617, -80.1918),
    ("Seattle", 47.6062, -122.3321),
    ("Boston", 42.3601, -71.0589),
    ("Denver", 39.7392, -104.9903),
    ("London", 51.5074, -0.1278),
    ("Toronto", 43.6532, -79.3832),
]

MERCHANT_PREFIXES = [
    "Apex", "Nova", "BluePeak", "Harbor", "Summit", "Metro", "Crest",
    "Solace", "Vertex", "Horizon", "Nimbus", "Pacific", "Vanguard", "Alder",
]


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def generate_synthetic_dataset(
    output_dir: Path,
    n_customers: int = 750,
    n_merchants: int = 160,
    n_transactions: int = 18000,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    Generate a reproducible synthetic payment transaction dataset explicitly
    labeled as synthetic. Embeds realistic fraud patterns (CNP cash-out, ATO,
    card testing / velocity bursts, and coordinated shared-device/IP fraud rings)
    alongside benign anomalies (shared household/office IPs, travel, holidays)
    so ML models and graph investigations operate on non-trivial signals.
    """
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir / "raw"
    sample_dir = output_dir / "sample"
    raw_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate Customers with home profiles & shared household/office benign infrastructure
    customers = []
    benign_shared_devices = [f"DEV_FAM_{i:03d}" for i in range(18)]
    benign_shared_ips = [f"10.42.{i // 25}.{i % 25 + 10}" for i in range(30)]
    fraud_ring_devices = [f"DEV_RING_{i:03d}" for i in range(10)]
    fraud_ring_ips = [f"198.51.100.{10 + i * 7}" for i in range(12)]

    for i in range(n_customers):
        city_name, lat, lon = CITIES[int(rng.integers(0, len(CITIES)))]
        # ~10% of customers legitimately share a family device or office IP
        if rng.random() < 0.08:
            dev_id = benign_shared_devices[int(rng.integers(0, len(benign_shared_devices)))]
        else:
            dev_id = f"DEV_{i:04d}_A"
        if rng.random() < 0.14:
            ip_addr = benign_shared_ips[int(rng.integers(0, len(benign_shared_ips)))]
        else:
            ip_addr = f"203.0.{int(rng.integers(1, 250))}.{int(rng.integers(2, 250))}"

        customers.append(
            {
                "customer_id": f"CUST_{i:04d}",
                "home_city": city_name,
                "home_lat": float(lat + rng.normal(0, 0.08)),
                "home_lon": float(lon + rng.normal(0, 0.08)),
                "avg_spend": float(np.clip(rng.lognormal(4.35, 0.55), 25, 480)),
                "spend_std": float(np.clip(rng.lognormal(3.65, 0.50), 15, 260)),
                "primary_device": dev_id,
                "secondary_device": f"DEV_{i:04d}_B",
                "primary_ip": ip_addr,
                "card_id": f"CARD_{i:04d}",
                "card_network": str(rng.choice(["Visa", "Mastercard", "Amex", "Discover"], p=[0.48, 0.34, 0.12, 0.06])),
                "account_age_days": int(rng.integers(15, 1800)),
            }
        )

    # 2. Generate Merchants (with a small set of high-risk cash-out merchants for ring topology)
    merchants = []
    suspicious_merchant_ids: List[str] = []
    cat_weights = np.array([0.18, 0.16, 0.08, 0.07, 0.13, 0.09, 0.08, 0.08, 0.03, 0.04, 0.03, 0.03])
    cat_weights /= cat_weights.sum()

    for m in range(n_merchants):
        cat = str(rng.choice(MERCHANT_CATEGORIES, p=cat_weights))
        city_name, lat, lon = CITIES[int(rng.integers(0, len(CITIES)))]
        is_cashout = (cat in {"electronics", "gift_cards", "crypto", "wire_transfer", "jewelry"}) and (len(suspicious_merchant_ids) < 8) and (m % 13 == 0)
        mid = f"MERCH_{m:03d}"
        if is_cashout:
            suspicious_merchant_ids.append(mid)
        prefix = MERCHANT_PREFIXES[m % len(MERCHANT_PREFIXES)]
        merchants.append(
            {
                "merchant_id": mid,
                "merchant_name": f"{prefix} {cat.replace('_', ' ').title()} #{m:02d}",
                "merchant_category": cat,
                "city": city_name,
                "lat": float(lat + rng.normal(0, 0.05)),
                "lon": float(lon + rng.normal(0, 0.05)),
                "is_high_risk_target": bool(is_cashout),
            }
        )
    if not suspicious_merchant_ids:
        suspicious_merchant_ids = [merchants[0]["merchant_id"]]

    merchants_by_cat: Dict[str, List[Dict]] = {c: [] for c in MERCHANT_CATEGORIES}
    merchants_by_id: Dict[str, Dict] = {}
    for m in merchants:
        merchants_by_cat[m["merchant_category"]].append(m)
        merchants_by_id[m["merchant_id"]] = m

    # 3. Assign timestamps over 30 days ending near 2026-12-28
    base_time = datetime(2026, 11, 28, 0, 0, 0, tzinfo=timezone.utc)
    raw_offsets = np.sort(rng.uniform(0, 30 * 24 * 3600, size=n_transactions))

    # Track causal history per customer, IP, device
    cust_amounts: Dict[str, List[float]] = {c["customer_id"]: [] for c in customers}
    cust_tx_times: Dict[str, List[datetime]] = {c["customer_id"]: [] for c in customers}
    cust_last_loc: Dict[str, Tuple[float, float]] = {
        c["customer_id"]: (c["home_lat"], c["home_lon"]) for c in customers
    }
    ip_seen_customers: Dict[str, set] = {}
    dev_seen_customers: Dict[str, set] = {}

    # Pre-plan fraud clusters (shared ring groups of 4-6 accounts per ring)
    ring_members: Dict[int, List[int]] = {}
    for r_id in range(len(fraud_ring_devices)):
        ring_members[r_id] = list(rng.choice(n_customers, size=int(rng.integers(4, 7)), replace=False))

    records = []
    # Pick ~3.4% fraud transactions distributed realistically across the timeline
    fraud_budget_ratio = 0.034
    for idx in range(n_transactions):
        ts = base_time + timedelta(seconds=float(raw_offsets[idx]))
        # Bias hour slightly toward daytime for legit transactions later
        is_fraud = 1 if rng.random() < fraud_budget_ratio else 0
        fraud_type = "legitimate"

        if is_fraud:
            fraud_type = str(
                rng.choice(
                    ["cnp_cashout", "account_takeover", "velocity_burst", "fraud_ring"],
                    p=[0.30, 0.28, 0.20, 0.22],
                )
            )
            if fraud_type == "fraud_ring":
                ring_id = int(rng.integers(0, len(fraud_ring_devices)))
                c_idx = int(rng.choice(ring_members[ring_id]))
                cust = customers[c_idx]
                device_id = fraud_ring_devices[ring_id]
                ip_address = fraud_ring_ips[ring_id % len(fraud_ring_ips)]
                mid = str(rng.choice(suspicious_merchant_ids))
                merch = merchants_by_id[mid]
                cat = merch["merchant_category"]
                is_online = 1
                device_consistency = 0 if rng.random() < 0.85 else 1
                amount = float(np.clip(cust["avg_spend"] * rng.uniform(2.8, 9.5), 140, 6200))
                geo_distance = float(np.clip(rng.gamma(2.8, 220), 40, 4800))
                # Push hour subtly toward late night / off hours
                if rng.random() < 0.55:
                    ts = ts.replace(hour=int(rng.choice([0, 1, 2, 3, 4, 22, 23])))
            elif fraud_type == "account_takeover":
                cust = customers[int(rng.integers(0, n_customers))]
                cat = str(rng.choice(["electronics", "crypto", "wire_transfer", "gift_cards", "jewelry", "travel"], p=[0.24, 0.20, 0.18, 0.16, 0.12, 0.10]))
                pool = merchants_by_cat[cat] or merchants
                merch = pool[int(rng.integers(0, len(pool)))]
                device_id = f"DEV_ATO_{int(rng.integers(1000, 9999))}"
                ip_address = f"192.0.2.{int(rng.integers(1, 250))}"
                is_online = 1 if rng.random() < 0.92 else 0
                device_consistency = 0
                amount = float(np.clip(cust["avg_spend"] * rng.uniform(3.2, 11.0), 180, 7500))
                geo_distance = float(np.clip(rng.gamma(4.0, 380), 180, 6800))
                if rng.random() < 0.65:
                    ts = ts.replace(hour=int(rng.choice([0, 1, 2, 3, 4, 5, 23])))
            elif fraud_type == "velocity_burst":
                cust = customers[int(rng.integers(0, n_customers))]
                cat = str(rng.choice(["gift_cards", "electronics", "retail", "crypto", "apparel"], p=[0.28, 0.25, 0.18, 0.17, 0.12]))
                pool = merchants_by_cat[cat] or merchants
                merch = pool[int(rng.integers(0, len(pool)))]
                device_id = cust["primary_device"] if rng.random() < 0.4 else f"DEV_BOT_{int(rng.integers(10, 99))}"
                ip_address = fraud_ring_ips[int(rng.integers(0, len(fraud_ring_ips)))] if rng.random() < 0.5 else f"198.18.{int(rng.integers(0, 50))}.{int(rng.integers(1, 250))}"
                is_online = 1
                device_consistency = 0 if rng.random() < 0.68 else 1
                amount = float(np.clip(cust["avg_spend"] * rng.uniform(1.6, 5.2), 25, 3200))
                geo_distance = float(np.clip(rng.gamma(2.2, 150), 15, 2600))
            else:  # cnp_cashout
                cust = customers[int(rng.integers(0, n_customers))]
                cat = str(rng.choice(["electronics", "jewelry", "gift_cards", "crypto", "wire_transfer"], p=[0.25, 0.18, 0.22, 0.18, 0.17]))
                pool = merchants_by_cat[cat] or merchants
                merch = pool[int(rng.integers(0, len(pool)))]
                device_id = f"DEV_NEW_{int(rng.integers(100, 9999))}" if rng.random() < 0.72 else cust["primary_device"]
                ip_address = f"203.0.{int(rng.integers(1, 250))}.{int(rng.integers(2, 250))}"
                is_online = 1
                device_consistency = 1 if device_id == cust["primary_device"] else 0
                amount = float(np.clip(cust["avg_spend"] * rng.uniform(2.5, 8.5), 110, 5800))
                geo_distance = float(np.clip(rng.gamma(2.5, 190), 5, 4200))
        else:
            cust = customers[int(rng.integers(0, n_customers))]
            # Legit category selection favors everyday categories
            legit_weights = np.array([0.22, 0.20, 0.09, 0.08, 0.14, 0.09, 0.06, 0.05, 0.02, 0.02, 0.015, 0.015])
            legit_weights /= legit_weights.sum()
            cat = str(rng.choice(MERCHANT_CATEGORIES, p=legit_weights))
            pool = merchants_by_cat[cat] or merchants
            merch = pool[int(rng.integers(0, len(pool)))]
            c_param = CATEGORY_PARAMS[cat]
            is_online = 1 if rng.random() < c_param["online_prob"] else 0
            # Most legit transactions use primary or secondary device
            r_dev = rng.random()
            if r_dev < 0.84:
                device_id = cust["primary_device"]
                device_consistency = 1
            elif r_dev < 0.94:
                device_id = cust["secondary_device"]
                device_consistency = 1
            else:
                # Benign new phone / browser
                device_id = f"DEV_LEGIT_{idx % 400:03d}"
                device_consistency = 0
            # Benign travel / VPN occasionally produces larger distance or foreign IP
            ip_address = cust["primary_ip"] if rng.random() < 0.86 else f"203.0.{int(rng.integers(1, 250))}.{int(rng.integers(2, 250))}"
            base_amt = max(5.0, float(rng.normal(0.55 * cust["avg_spend"] + 0.45 * c_param["mean"], 0.6 * cust["spend_std"])))
            # Occasional legitimate big purchase (false positive challenge!)
            if rng.random() < 0.035:
                base_amt *= float(rng.uniform(2.5, 5.2))
            amount = float(np.clip(base_amt, 2.5, 6500))
            if cat == "travel" and rng.random() < 0.35:
                geo_distance = float(np.clip(rng.gamma(3.0, 320), 60, 4800))
            else:
                prev_lat, prev_lon = cust_last_loc[cust["customer_id"]]
                raw_dist = _haversine_km(prev_lat, prev_lon, merch["lat"], merch["lon"])
                geo_distance = float(np.clip(rng.exponential(18) if rng.random() < 0.85 else raw_dist * 0.25 + rng.exponential(80), 0.2, 3200))

        # Causal per-customer history BEFORE current tx
        cid = cust["customer_id"]
        prev_amts = cust_amounts[cid]
        if len(prev_amts) >= 2:
            hist_mean = float(np.mean(prev_amts[-30:]))
            hist_std = float(max(np.std(prev_amts[-30:]), 12.0))
        else:
            hist_mean = cust["avg_spend"]
            hist_std = max(cust["spend_std"], 15.0)

        prev_times = cust_tx_times[cid]
        # Count prior tx within 24h
        cutoff_24h = ts - timedelta(hours=24)
        tx_freq_24h = sum(1 for t in prev_times[-40:] if cutoff_24h <= t <= ts)
        if prev_times:
            delta_min = max(0.2, (ts - prev_times[-1]).total_seconds() / 60.0)
        else:
            delta_min = float(rng.uniform(180, 2880))

        # Make velocity burst / ring actually show realistic elevated velocity
        if is_fraud and fraud_type == "velocity_burst":
            tx_freq_24h = max(tx_freq_24h + int(rng.integers(4, 12)), 5)
            delta_min = float(rng.uniform(0.4, 9.0))
        elif is_fraud and fraud_type == "fraud_ring":
            tx_freq_24h = max(tx_freq_24h + int(rng.integers(1, 6)), 2)
            delta_min = float(min(delta_min, rng.uniform(1.0, 28.0)))
        elif is_fraud and fraud_type == "account_takeover":
            tx_freq_24h = max(tx_freq_24h + int(rng.integers(1, 5)), 2)
            delta_min = float(min(delta_min, rng.uniform(1.5, 45.0)))
        elif not is_fraud and rng.random() < 0.04:
            # Benign burst (e.g. shopping trip)
            tx_freq_24h = tx_freq_24h + int(rng.integers(3, 6))
            delta_min = float(rng.uniform(2.0, 15.0))

        # Causal shared-entity counts (distinct accounts seen BEFORE this tx)
        prior_ip_custs = ip_seen_customers.get(ip_address, set())
        prior_dev_custs = dev_seen_customers.get(device_id, set())
        ip_shared_count = len(prior_ip_custs - {cid})
        dev_shared_count = len(prior_dev_custs - {cid})

        # Update causal trackers
        cust_amounts[cid].append(amount)
        cust_tx_times[cid].append(ts)
        cust_last_loc[cid] = (merch["lat"], merch["lon"])
        ip_seen_customers.setdefault(ip_address, set()).add(cid)
        dev_seen_customers.setdefault(device_id, set()).add(cid)

        # Introduce slight realistic missingness (~1.2%) to test cleaning pipeline
        rec_geo = None if (rng.random() < 0.012 and idx > 50) else round(geo_distance, 2)
        rec_delta = None if (rng.random() < 0.010 and idx > 50) else round(delta_min, 2)

        records.append(
            {
                "transaction_id": f"TXN_{idx + 1:06d}",
                "timestamp": ts.isoformat(),
                "customer_id": cid,
                "card_id": cust["card_id"],
                "card_network": cust["card_network"],
                "merchant_id": merch["merchant_id"],
                "merchant_name": merch["merchant_name"],
                "merchant_category": cat,
                "device_id": device_id,
                "ip_address": ip_address,
                "amount": round(amount, 2),
                "hour": int(ts.hour),
                "day_of_week": int(ts.weekday()),
                "is_online": int(is_online),
                "tx_frequency_24h": int(tx_freq_24h),
                "time_since_prev_tx_min": rec_delta,
                "geo_distance_km": rec_geo,
                "device_consistency": int(device_consistency),
                "customer_avg_amount": round(hist_mean, 2),
                "customer_std_amount": round(hist_std, 2),
                "ip_account_count_prior": int(ip_shared_count),
                "device_account_count_prior": int(dev_shared_count),
                "is_fraud": int(is_fraud),
                "fraud_scenario": fraud_type,
                "is_synthetic": True,
            }
        )

    df = pd.DataFrame(records)
    # Sort strictly chronologically for leakage-free splitting
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Hold out final 120 rows as a demo streaming sample file
    demo_df = df.tail(120).copy()
    full_path = raw_dir / "transactions_synthetic.csv"
    demo_path = sample_dir / "demo_transactions.csv"
    df.to_csv(full_path, index=False)
    demo_df.to_csv(demo_path, index=False)

    metadata = {
        "dataset_name": "PayGuard AI Synthetic Payment Transactions",
        "is_synthetic": True,
        "seed": seed,
        "n_transactions": int(len(df)),
        "n_customers": int(df["customer_id"].nunique()),
        "n_merchants": int(df["merchant_id"].nunique()),
        "n_devices": int(df["device_id"].nunique()),
        "n_ips": int(df["ip_address"].nunique()),
        "fraud_count": int(df["is_fraud"].sum()),
        "fraud_rate": round(float(df["is_fraud"].mean()), 5),
        "fraud_scenario_counts": df["fraud_scenario"].value_counts().to_dict(),
        "time_range_start": str(df["timestamp"].min()),
        "time_range_end": str(df["timestamp"].max()),
        "missing_values": df.isna().sum().to_dict(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(raw_dir / "dataset_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return df, demo_df, metadata
