from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.app.ml.data_generator import CATEGORY_PARAMS, MERCHANT_CATEGORIES

NUMERIC_FEATURES: List[str] = [
    "amount",
    "log_amount",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "is_weekend",
    "is_night",
    "is_online",
    "tx_frequency_24h",
    "time_since_prev_tx_min",
    "geo_distance_km",
    "device_consistency",
    "customer_avg_amount",
    "amount_to_avg_ratio",
    "spending_deviation_zscore",
    "merchant_category_risk",
    "ip_account_count_prior",
    "device_account_count_prior",
    "is_velocity_burst",
    "cnp_x_new_device",
]

CATEGORICAL_FEATURES: List[str] = ["merchant_category"]

ALL_INPUT_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def compute_category_risk_map(train_df: pd.DataFrame, smoothing: float = 25.0) -> Dict[str, float]:
    """
    Smoothed target encoding computed STRICTLY on the training split
    to prevent target leakage into validation/test sets.
    """
    global_rate = float(train_df["is_fraud"].mean())
    mapping: Dict[str, float] = {}
    stats = train_df.groupby("merchant_category")["is_fraud"].agg(["count", "mean"])
    for cat in MERCHANT_CATEGORIES:
        if cat in stats.index:
            cnt = float(stats.loc[cat, "count"])
            cat_mean = float(stats.loc[cat, "mean"])
            mapping[cat] = float((cnt * cat_mean + smoothing * global_rate) / (cnt + smoothing))
        else:
            mapping[cat] = CATEGORY_PARAMS.get(cat, {}).get("base_risk", global_rate)
    return mapping


def engineer_features(
    df: pd.DataFrame,
    category_risk_map: Dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Clean raw transaction data and derive domain-specific fraud features.
    Works identically for batch training DataFrames and single-row inference.
    """
    out = df.copy()

    # Coerce numeric columns cleanly
    for col, default in [
        ("amount", 0.0),
        ("hour", 12),
        ("day_of_week", 2),
        ("is_online", 0),
        ("tx_frequency_24h", 1),
        ("device_consistency", 1),
        ("customer_avg_amount", 90.0),
        ("customer_std_amount", 45.0),
        ("ip_account_count_prior", 0),
        ("device_account_count_prior", 0),
    ]:
        if col not in out.columns:
            out[col] = default
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(default)

    # Keep missing values in geo_distance_km & time_since_prev_tx_min so SimpleImputer handles them
    for opt_col in ("geo_distance_km", "time_since_prev_tx_min"):
        if opt_col not in out.columns:
            out[opt_col] = np.nan
        else:
            out[opt_col] = pd.to_numeric(out[opt_col], errors="coerce")

    if "merchant_category" not in out.columns:
        out["merchant_category"] = "retail"
    out["merchant_category"] = out["merchant_category"].fillna("retail").astype(str).str.lower()
    out.loc[~out["merchant_category"].isin(MERCHANT_CATEGORIES), "merchant_category"] = "retail"

    # Clamp negative amounts / durations defensively
    out["amount"] = out["amount"].clip(lower=0.01)
    out["customer_avg_amount"] = out["customer_avg_amount"].clip(lower=5.0)
    out["customer_std_amount"] = out["customer_std_amount"].clip(lower=10.0)
    out["hour"] = out["hour"].clip(0, 23)
    out["day_of_week"] = out["day_of_week"].clip(0, 6)

    # Engineered features
    out["log_amount"] = np.log1p(out["amount"])
    out["hour_sin"] = np.sin(2.0 * math.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2.0 * math.pi * out["hour"] / 24.0)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(float)
    out["is_night"] = out["hour"].isin([0, 1, 2, 3, 4, 5, 23]).astype(float)
    out["amount_to_avg_ratio"] = (out["amount"] / out["customer_avg_amount"]).clip(0.0, 50.0)
    out["spending_deviation_zscore"] = (
        (out["amount"] - out["customer_avg_amount"]) / out["customer_std_amount"]
    ).clip(-10.0, 25.0)

    fallback_risk = {k: v["base_risk"] for k, v in CATEGORY_PARAMS.items()}
    risk_map = category_risk_map or fallback_risk
    out["merchant_category_risk"] = out["merchant_category"].map(risk_map).fillna(0.025).astype(float)

    delta_filled = out["time_since_prev_tx_min"].fillna(180.0)
    out["is_velocity_burst"] = ((delta_filled < 10.0) & (out["tx_frequency_24h"] >= 5)).astype(float)
    out["cnp_x_new_device"] = (out["is_online"] * (1.0 - out["device_consistency"])).astype(float)

    return out[ALL_INPUT_FEATURES]


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    categories=[MERCHANT_CATEGORIES],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    names: List[str] = list(NUMERIC_FEATURES)
    ohe: OneHotEncoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    for cat in ohe.categories_[0]:
        names.append(f"cat_{cat}")
    return names


def time_based_split(
    df: pd.DataFrame,
    train_ratio: float = 0.65,
    val_ratio: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological train/val/test split to eliminate future-to-past leakage."""
    ordered = df.sort_values("timestamp").reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    return (
        ordered.iloc[:train_end].copy(),
        ordered.iloc[train_end:val_end].copy(),
        ordered.iloc[val_end:].copy(),
    )
