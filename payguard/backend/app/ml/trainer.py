from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import torch
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier

from backend.app.ml.data_generator import generate_synthetic_dataset
from backend.app.ml.explainer import compute_global_shap_summary, human_feature_label
from backend.app.ml.features import (
    build_preprocessor,
    compute_category_risk_map,
    engineer_features,
    get_feature_names,
    time_based_split,
)
from backend.app.ml.pytorch_model import predict_pytorch_proba, train_pytorch_model

logger = logging.getLogger(__name__)
MODEL_VERSION = "v1.0.0"


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 80) -> List[Dict[str, float]]:
    if len(x) <= max_points:
        idxs = np.arange(len(x))
    else:
        idxs = np.linspace(0, len(x) - 1, max_points).astype(int)
    return [{"x": round(float(x[i]), 4), "y": round(float(y[i]), 4)} for i in idxs]


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> Dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    return {
        "threshold": round(float(threshold), 3),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _threshold_sweep(y_true: np.ndarray, probs: np.ndarray) -> List[Dict[str, float]]:
    sweep = []
    for thr in np.linspace(0.05, 0.95, 19):
        m = evaluate_predictions(y_true, probs, float(thr))
        sweep.append(
            {
                "threshold": m["threshold"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "fpr": m["fpr"],
                "fnr": m["fnr"],
                "tp": m["confusion_matrix"]["tp"],
                "fp": m["confusion_matrix"]["fp"],
                "fn": m["confusion_matrix"]["fn"],
                "tn": m["confusion_matrix"]["tn"],
            }
        )
    return sweep


def _find_best_f1_threshold(y_val: np.ndarray, val_probs: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.15, 0.90, 76):
        preds = (val_probs >= t).astype(int)
        score = f1_score(y_val, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return round(best_t, 3)


def _measure_latency_ms(fn, X: np.ndarray, repeats: int = 3) -> float:
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = fn(X)
        times.append((time.perf_counter() - t0) * 1000.0)
    total_ms = float(np.median(times))
    return round(total_ms / max(len(X), 1), 4)


def run_training_pipeline(
    data_dir: Path,
    model_dir: Path,
    seed: int = 42,
    regenerate_data: bool = False,
) -> Dict[str, Any]:
    data_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = data_dir / "raw" / "transactions_synthetic.csv"

    if regenerate_data or not raw_csv.exists():
        logger.info("Generating reproducible synthetic dataset (seed=%d)...", seed)
        df, _, dataset_meta = generate_synthetic_dataset(data_dir, seed=seed)
    else:
        df = pd.read_csv(raw_csv)
        meta_path = data_dir / "raw" / "dataset_metadata.json"
        dataset_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    # Chronological leakage-free split
    train_df, val_df, test_df = time_based_split(df, train_ratio=0.65, val_ratio=0.15)
    category_risk_map = compute_category_risk_map(train_df)

    X_train_raw = engineer_features(train_df, category_risk_map)
    X_val_raw = engineer_features(val_df, category_risk_map)
    X_test_raw = engineer_features(test_df, category_risk_map)

    y_train = train_df["is_fraud"].to_numpy(dtype=int)
    y_val = val_df["is_fraud"].to_numpy(dtype=int)
    y_test = test_df["is_fraud"].to_numpy(dtype=int)

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_val = preprocessor.transform(X_val_raw)
    X_test = preprocessor.transform(X_test_raw)
    feature_names = get_feature_names(preprocessor)

    # Save shared preprocessing artifacts
    joblib.dump(preprocessor, model_dir / "preprocessor.joblib")
    with open(model_dir / "feature_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "version": MODEL_VERSION,
                "feature_names": feature_names,
                "category_risk_map": category_risk_map,
                "n_train": int(len(train_df)),
                "n_val": int(len(val_df)),
                "n_test": int(len(test_df)),
                "train_fraud_rate": round(float(y_train.mean()), 5),
                "val_fraud_rate": round(float(y_val.mean()), 5),
                "test_fraud_rate": round(float(y_test.mean()), 5),
            },
            f,
            indent=2,
        )

    # Save background slice for LinearExplainer / PyTorch Integrated Gradients
    rng = np.random.default_rng(seed)
    bg_idx = rng.choice(len(X_train), size=min(160, len(X_train)), replace=False)
    background = X_train[bg_idx]
    np.save(model_dir / "shap_background.npy", background)

    # Optional SMOTE ablation experiment for Logistic Regression (documented truthfully)
    smote = SMOTE(random_state=seed, sampling_strategy=0.25)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    lr_smote = LogisticRegression(max_iter=1000, C=0.8, random_state=seed)
    lr_smote.fit(X_train_smote, y_train_smote)
    lr_smote_probs = lr_smote.predict_proba(X_test)[:, 1]
    smote_benchmark = {
        "model": "logistic_regression_with_smote",
        "sampling_strategy": 0.25,
        "resampled_train_size": int(len(y_train_smote)),
        **evaluate_predictions(y_test, lr_smote_probs, 0.50),
    }

    pos_count = max(int(y_train.sum()), 1)
    neg_count = max(int(len(y_train) - pos_count), 1)
    scale_pos_weight = float(neg_count / pos_count)

    models_results: Dict[str, Any] = {}
    shap_summaries: Dict[str, Any] = {}
    training_curves: Dict[str, Any] = {}

    # 1. Logistic Regression
    t0 = time.perf_counter()
    lr = LogisticRegression(max_iter=1000, C=0.8, class_weight="balanced", random_state=seed)
    lr.fit(X_train, y_train)
    lr_train_s = round(time.perf_counter() - t0, 3)
    joblib.dump(lr, model_dir / "logistic_regression.joblib")
    lr_val = lr.predict_proba(X_val)[:, 1]
    lr_test = lr.predict_proba(X_test)[:, 1]
    lr_best_t = _find_best_f1_threshold(y_val, lr_val)
    lr_lat = _measure_latency_ms(lambda x: lr.predict_proba(x)[:, 1], X_test)
    lr_imp = sorted(
        [
            {"feature": fn, "label": human_feature_label(fn), "importance": round(float(abs(c)), 5)}
            for fn, c in zip(feature_names, lr.coef_[0], strict=False)
        ],
        key=lambda d: d["importance"],
        reverse=True,
    )[:14]
    fpr_arr, tpr_arr, _ = roc_curve(y_test, lr_test)
    prec_arr, rec_arr, _ = precision_recall_curve(y_test, lr_test)
    models_results["logistic_regression"] = {
        "name": "logistic_regression",
        "display_name": "Logistic Regression",
        "framework": "scikit-learn",
        "version": MODEL_VERSION,
        "train_time_s": lr_train_s,
        "inference_latency_ms": lr_lat,
        "optimal_threshold": lr_best_t,
        "metrics_default_threshold": evaluate_predictions(y_test, lr_test, 0.50),
        "metrics_optimal_threshold": evaluate_predictions(y_test, lr_test, lr_best_t),
        "threshold_sweep": _threshold_sweep(y_test, lr_test),
        "roc_curve": _downsample_curve(fpr_arr, tpr_arr),
        "pr_curve": _downsample_curve(rec_arr, prec_arr),
        "feature_importance": lr_imp,
        "hyperparameters": {"C": 0.8, "class_weight": "balanced", "max_iter": 1000},
    }
    shap_summaries["logistic_regression"] = compute_global_shap_summary(
        "logistic_regression", lr, X_test, background, feature_names
    )

    # 2. Random Forest
    t0 = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=220,
        max_depth=12,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    rf.fit(X_train, y_train)
    rf_train_s = round(time.perf_counter() - t0, 3)
    joblib.dump(rf, model_dir / "random_forest.joblib")
    rf_val = rf.predict_proba(X_val)[:, 1]
    rf_test = rf.predict_proba(X_test)[:, 1]
    rf_best_t = _find_best_f1_threshold(y_val, rf_val)
    rf_lat = _measure_latency_ms(lambda x: rf.predict_proba(x)[:, 1], X_test)
    rf_imp = sorted(
        [
            {"feature": fn, "label": human_feature_label(fn), "importance": round(float(v), 5)}
            for fn, v in zip(feature_names, rf.feature_importances_, strict=False)
        ],
        key=lambda d: d["importance"],
        reverse=True,
    )[:14]
    fpr_arr, tpr_arr, _ = roc_curve(y_test, rf_test)
    prec_arr, rec_arr, _ = precision_recall_curve(y_test, rf_test)
    models_results["random_forest"] = {
        "name": "random_forest",
        "display_name": "Random Forest",
        "framework": "scikit-learn",
        "version": MODEL_VERSION,
        "train_time_s": rf_train_s,
        "inference_latency_ms": rf_lat,
        "optimal_threshold": rf_best_t,
        "metrics_default_threshold": evaluate_predictions(y_test, rf_test, 0.50),
        "metrics_optimal_threshold": evaluate_predictions(y_test, rf_test, rf_best_t),
        "threshold_sweep": _threshold_sweep(y_test, rf_test),
        "roc_curve": _downsample_curve(fpr_arr, tpr_arr),
        "pr_curve": _downsample_curve(rec_arr, prec_arr),
        "feature_importance": rf_imp,
        "hyperparameters": {"n_estimators": 220, "max_depth": 12, "min_samples_leaf": 4, "class_weight": "balanced_subsample"},
    }
    shap_summaries["random_forest"] = compute_global_shap_summary(
        "random_forest", rf, X_test, background, feature_names
    )

    # 3. XGBoost
    t0 = time.perf_counter()
    xgb = XGBClassifier(
        n_estimators=260,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.5,
        scale_pos_weight=min(scale_pos_weight, 30.0),
        eval_metric="aucpr",
        early_stopping_rounds=25,
        random_state=seed,
        n_jobs=-1,
    )
    xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    xgb_train_s = round(time.perf_counter() - t0, 3)
    joblib.dump(xgb, model_dir / "xgboost.joblib")
    xgb_val = xgb.predict_proba(X_val)[:, 1]
    xgb_test = xgb.predict_proba(X_test)[:, 1]
    xgb_best_t = _find_best_f1_threshold(y_val, xgb_val)
    xgb_lat = _measure_latency_ms(lambda x: xgb.predict_proba(x)[:, 1], X_test)
    xgb_imp = sorted(
        [
            {"feature": fn, "label": human_feature_label(fn), "importance": round(float(v), 5)}
            for fn, v in zip(feature_names, xgb.feature_importances_, strict=False)
        ],
        key=lambda d: d["importance"],
        reverse=True,
    )[:14]
    fpr_arr, tpr_arr, _ = roc_curve(y_test, xgb_test)
    prec_arr, rec_arr, _ = precision_recall_curve(y_test, xgb_test)
    models_results["xgboost"] = {
        "name": "xgboost",
        "display_name": "XGBoost",
        "framework": "xgboost",
        "version": MODEL_VERSION,
        "train_time_s": xgb_train_s,
        "inference_latency_ms": xgb_lat,
        "optimal_threshold": xgb_best_t,
        "metrics_default_threshold": evaluate_predictions(y_test, xgb_test, 0.50),
        "metrics_optimal_threshold": evaluate_predictions(y_test, xgb_test, xgb_best_t),
        "threshold_sweep": _threshold_sweep(y_test, xgb_test),
        "roc_curve": _downsample_curve(fpr_arr, tpr_arr),
        "pr_curve": _downsample_curve(rec_arr, prec_arr),
        "feature_importance": xgb_imp,
        "hyperparameters": {
            "n_estimators": 260,
            "best_iteration": int(getattr(xgb, "best_iteration", 260)),
            "max_depth": 5,
            "learning_rate": 0.05,
            "scale_pos_weight": round(min(scale_pos_weight, 30.0), 2),
        },
    }
    shap_summaries["xgboost"] = compute_global_shap_summary(
        "xgboost", xgb, X_test, background, feature_names
    )

    # 4. PyTorch Neural Network
    t0 = time.perf_counter()
    nn_model, nn_history = train_pytorch_model(X_train, y_train, X_val, y_val, epochs=28, seed=seed)
    nn_train_s = round(time.perf_counter() - t0, 3)
    torch.save(
        {"state_dict": nn_model.state_dict(), "input_dim": int(X_train.shape[1])},
        model_dir / "pytorch_nn.pt",
    )
    training_curves["pytorch_nn"] = nn_history
    nn_val = predict_pytorch_proba(nn_model, X_val)
    nn_test = predict_pytorch_proba(nn_model, X_test)
    nn_best_t = _find_best_f1_threshold(y_val, nn_val)
    nn_lat = _measure_latency_ms(lambda x: predict_pytorch_proba(nn_model, x), X_test)
    fpr_arr, tpr_arr, _ = roc_curve(y_test, nn_test)
    prec_arr, rec_arr, _ = precision_recall_curve(y_test, nn_test)
    nn_shap = compute_global_shap_summary("pytorch_nn", nn_model, X_test, background, feature_names)
    nn_imp = [
        {"feature": x["feature"], "label": x["label"], "importance": x["mean_abs_shap"]}
        for x in nn_shap["global_importance"]
    ]
    models_results["pytorch_nn"] = {
        "name": "pytorch_nn",
        "display_name": "PyTorch Neural Network",
        "framework": "pytorch",
        "version": MODEL_VERSION,
        "train_time_s": nn_train_s,
        "inference_latency_ms": nn_lat,
        "optimal_threshold": nn_best_t,
        "metrics_default_threshold": evaluate_predictions(y_test, nn_test, 0.50),
        "metrics_optimal_threshold": evaluate_predictions(y_test, nn_test, nn_best_t),
        "threshold_sweep": _threshold_sweep(y_test, nn_test),
        "roc_curve": _downsample_curve(fpr_arr, tpr_arr),
        "pr_curve": _downsample_curve(rec_arr, prec_arr),
        "feature_importance": nn_imp,
        "hyperparameters": {"architecture": "128-64-32-1 SiLU+BN+Dropout(0.25)", "epochs": 28, "optimizer": "AdamW"},
    }
    shap_summaries["pytorch_nn"] = nn_shap

    # Select best model by test PR-AUC (primary metric for imbalanced fraud detection)
    best_model = max(
        models_results.values(),
        key=lambda m: m["metrics_optimal_threshold"]["pr_auc"],
    )["name"]

    evaluation_report = {
        "version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "split_strategy": "chronological_65_15_20_leakage_free",
        "best_model_by_pr_auc": best_model,
        "dataset_summary": dataset_meta,
        "split_sizes": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "smote_ablation": smote_benchmark,
        "models": models_results,
        "shap_summaries": shap_summaries,
        "training_curves": training_curves,
    }

    with open(model_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(evaluation_report, f, indent=2)

    # Marker file for git
    (model_dir / ".gitkeep").touch()

    logger.info("Training complete. Best model by PR-AUC: %s", best_model)
    return evaluation_report
