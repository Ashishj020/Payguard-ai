from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import torch

from backend.app.core.config import get_settings
from backend.app.ml.explainer import compute_shap_values, format_local_explanation
from backend.app.ml.features import engineer_features
from backend.app.ml.pytorch_model import FraudMLP, predict_pytorch_proba

logger = logging.getLogger(__name__)


def risk_category_from_score(score: int) -> str:
    if score >= 80:
        return "Critical"
    if score >= 60:
        return "High"
    if score >= 30:
        return "Medium"
    return "Low"


class FraudPredictor:
    """Loads versioned ML artifacts and performs real-time fraud scoring + SHAP."""

    def __init__(self, model_dir: Optional[Path] = None) -> None:
        settings = get_settings()
        self.model_dir = model_dir or settings.model_dir_path
        self.default_model_name = settings.ACTIVE_MODEL_NAME
        self.default_threshold = settings.DEFAULT_THRESHOLD
        self.preprocessor = None
        self.feature_names: List[str] = []
        self.category_risk_map: Dict[str, float] = {}
        self.background: Optional[np.ndarray] = None
        self.models: Dict[str, Any] = {}
        self.evaluation_report: Dict[str, Any] = {}
        self.version: str = "untrained"
        self.loaded: bool = False
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        prep_path = self.model_dir / "preprocessor.joblib"
        meta_path = self.model_dir / "feature_metadata.json"
        eval_path = self.model_dir / "evaluation_report.json"
        if not (prep_path.exists() and meta_path.exists() and eval_path.exists()):
            logger.warning("ML artifacts not found in %s. Run scripts/train_models.py first.", self.model_dir)
            return

        self.preprocessor = joblib.load(prep_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.feature_names = meta["feature_names"]
        self.category_risk_map = meta["category_risk_map"]
        self.version = meta.get("version", "v1.0.0")
        self.evaluation_report = json.loads(eval_path.read_text(encoding="utf-8"))

        bg_path = self.model_dir / "shap_background.npy"
        if bg_path.exists():
            self.background = np.load(bg_path)

        for name in ("logistic_regression", "random_forest", "xgboost"):
            p = self.model_dir / f"{name}.joblib"
            if p.exists():
                self.models[name] = joblib.load(p)

        pt_path = self.model_dir / "pytorch_nn.pt"
        if pt_path.exists():
            ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
            nn_model = FraudMLP(input_dim=int(ckpt["input_dim"]))
            nn_model.load_state_dict(ckpt["state_dict"])
            nn_model.eval()
            self.models["pytorch_nn"] = nn_model

        if self.default_model_name not in self.models and self.models:
            self.default_model_name = next(iter(self.models.keys()))

        self.loaded = bool(self.models)
        logger.info("Loaded ML models (%s): %s", self.version, list(self.models.keys()))

    def reload(self) -> None:
        self.models.clear()
        self.loaded = False
        self._load_artifacts()

    def _predict_proba_matrix(self, model_name: str, X: np.ndarray) -> np.ndarray:
        model = self.models[model_name]
        if model_name == "pytorch_nn":
            return predict_pytorch_proba(model, X)
        return model.predict_proba(X)[:, 1]

    def predict_one(
        self,
        tx_data: Dict[str, Any],
        model_name: Optional[str] = None,
        threshold: Optional[float] = None,
        include_shap: bool = True,
    ) -> Dict[str, Any]:
        results = self.predict_batch(
            [tx_data],
            model_name=model_name,
            threshold=threshold,
            include_shap=include_shap,
        )
        return results[0]

    def predict_batch(
        self,
        transactions: List[Dict[str, Any]],
        model_name: Optional[str] = None,
        threshold: Optional[float] = None,
        include_shap: bool = True,
    ) -> List[Dict[str, Any]]:
        if not self.loaded:
            raise RuntimeError("ML models are not trained or loaded yet. Run scripts/train_models.py.")
        chosen = model_name or self.default_model_name
        if chosen not in self.models:
            raise ValueError(f"Unknown model '{chosen}'. Available: {list(self.models.keys())}")

        model_info = self.evaluation_report.get("models", {}).get(chosen, {})
        thr = float(threshold if threshold is not None else model_info.get("optimal_threshold", self.default_threshold))

        t0 = time.perf_counter()
        raw_df = pd.DataFrame(transactions)
        eng_df = engineer_features(raw_df, self.category_risk_map)
        X = self.preprocessor.transform(eng_df)
        probs = self._predict_proba_matrix(chosen, X)
        latency_per_tx = round(((time.perf_counter() - t0) * 1000.0) / max(len(transactions), 1), 3)

        shap_matrix = None
        base_value = 0.0
        if include_shap:
            bg = self.background if self.background is not None else X
            shap_matrix, base_value = compute_shap_values(chosen, self.models[chosen], X, bg)

        now_iso = datetime.now(timezone.utc).isoformat()
        outputs: List[Dict[str, Any]] = []
        for idx, prob in enumerate(probs):
            p = float(np.clip(prob, 0.0, 1.0))
            risk_score = int(round(p * 100))
            category = risk_category_from_score(risk_score)
            predicted_fraud = bool(p >= thr)
            raw_row = eng_df.iloc[idx].to_dict()
            raw_row["merchant_category"] = str(raw_df.iloc[idx].get("merchant_category", "retail"))

            explanation = None
            top_features: List[Dict[str, Any]] = []
            if shap_matrix is not None:
                explanation = format_local_explanation(
                    shap_matrix[idx], raw_row, self.feature_names, base_value, top_k=10
                )
                top_features = explanation["top_features"][:5]

            outputs.append(
                {
                    "transaction_id": transactions[idx].get("transaction_id"),
                    "fraud_probability": round(p, 5),
                    "risk_score": risk_score,
                    "risk_category": category,
                    "predicted_fraud": predicted_fraud,
                    "threshold_used": round(thr, 3),
                    "model_name": chosen,
                    "model_version": self.version,
                    "latency_ms": latency_per_tx,
                    "timestamp": now_iso,
                    "top_contributing_features": top_features,
                    "shap_explanation": explanation,
                }
            )
        return outputs


_predictor_singleton: Optional[FraudPredictor] = None


def get_predictor() -> FraudPredictor:
    global _predictor_singleton
    if _predictor_singleton is None:
        _predictor_singleton = FraudPredictor()
    return _predictor_singleton
