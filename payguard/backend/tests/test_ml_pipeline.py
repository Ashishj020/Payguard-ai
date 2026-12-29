from __future__ import annotations

import numpy as np
import pandas as pd

from backend.app.ml.features import (
    ALL_INPUT_FEATURES,
    compute_category_risk_map,
    engineer_features,
    time_based_split,
)
from backend.app.ml.predictor import get_predictor


def test_feature_engineering_and_missing_values():
    df = pd.DataFrame(
        [
            {
                "amount": 500.0,
                "hour": 2,
                "day_of_week": 6,
                "is_online": 1,
                "tx_frequency_24h": 7,
                "time_since_prev_tx_min": np.nan,
                "geo_distance_km": np.nan,
                "device_consistency": 0,
                "customer_avg_amount": 100.0,
                "customer_std_amount": 40.0,
                "merchant_category": "crypto",
                "ip_account_count_prior": 3,
                "device_account_count_prior": 2,
            },
            {
                "amount": -10.0,  # should clamp defensively
                "hour": 14,
                "day_of_week": 2,
                "is_online": 0,
                "tx_frequency_24h": 1,
                "time_since_prev_tx_min": 240.0,
                "geo_distance_km": 3.5,
                "device_consistency": 1,
                "customer_avg_amount": 80.0,
                "customer_std_amount": 25.0,
                "merchant_category": "unknown_category",  # mapped to retail
                "ip_account_count_prior": 0,
                "device_account_count_prior": 0,
            },
        ]
    )
    out = engineer_features(df)
    assert list(out.columns) == ALL_INPUT_FEATURES
    assert out.loc[0, "amount_to_avg_ratio"] == 5.0
    assert out.loc[0, "is_night"] == 1.0
    assert out.loc[0, "cnp_x_new_device"] == 1.0
    assert np.isnan(out.loc[0, "geo_distance_km"])
    assert out.loc[1, "amount"] >= 0.01
    assert out.loc[1, "merchant_category"] == "retail"


def test_chronological_split_prevents_leakage():
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=100, freq="h").astype(str),
            "merchant_category": ["grocery"] * 50 + ["crypto"] * 50,
            "is_fraud": [0] * 90 + [1] * 10,
        }
    )
    train_df, val_df, test_df = time_based_split(df, 0.65, 0.15)
    assert len(train_df) == 65
    assert len(val_df) == 15
    assert len(test_df) == 20
    assert train_df["timestamp"].max() < val_df["timestamp"].min()
    assert val_df["timestamp"].max() < test_df["timestamp"].min()

    # Smoothed target encoding computed strictly on train split
    risk_map = compute_category_risk_map(train_df)
    assert "crypto" in risk_map
    assert risk_map["crypto"] == risk_map["grocery"]  # zero fraud in train -> no future leakage


def test_all_four_models_predict_and_shap():
    predictor = get_predictor()
    assert predictor.loaded
    for mname in ("logistic_regression", "random_forest", "xgboost", "pytorch_nn"):
        assert mname in predictor.models

    risky_tx = {
        "transaction_id": "TXN_TEST_HIGH",
        "amount": 2400.0,
        "hour": 2,
        "day_of_week": 6,
        "is_online": 1,
        "merchant_category": "crypto",
        "tx_frequency_24h": 9,
        "time_since_prev_tx_min": 1.2,
        "geo_distance_km": 2200.0,
        "device_consistency": 0,
        "customer_avg_amount": 85.0,
        "customer_std_amount": 35.0,
        "ip_account_count_prior": 4,
        "device_account_count_prior": 3,
    }
    safe_tx = {
        "transaction_id": "TXN_TEST_LOW",
        "amount": 42.0,
        "hour": 13,
        "day_of_week": 2,
        "is_online": 0,
        "merchant_category": "grocery",
        "tx_frequency_24h": 1,
        "time_since_prev_tx_min": 520.0,
        "geo_distance_km": 2.4,
        "device_consistency": 1,
        "customer_avg_amount": 55.0,
        "customer_std_amount": 22.0,
        "ip_account_count_prior": 0,
        "device_account_count_prior": 0,
    }

    for mname in ("logistic_regression", "random_forest", "xgboost", "pytorch_nn"):
        r_hi = predictor.predict_one(risky_tx, model_name=mname, include_shap=True)
        r_lo = predictor.predict_one(safe_tx, model_name=mname, include_shap=True)
        assert r_hi["fraud_probability"] > r_lo["fraud_probability"]
        assert 0 <= r_hi["risk_score"] <= 100
        assert r_hi["risk_category"] in ("Low", "Medium", "High", "Critical")
        assert r_hi["shap_explanation"] is not None
        assert len(r_hi["shap_explanation"]["top_features"]) >= 5
        # Verify real non-zero SHAP attributions
        assert any(abs(f["shap_value"]) > 1e-4 for f in r_hi["shap_explanation"]["top_features"])
