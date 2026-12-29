from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import pandas as pd
from sqlalchemy.orm import Session

from backend.app.agents.investigation_graph import run_investigation
from backend.app.core.config import get_settings
from backend.app.core.security import hash_password
from backend.app.database.models import (
    Investigation,
    InvestigationFinding,
    ModelVersion,
    Prediction,
    Transaction,
    User,
)
from backend.app.database.session import init_db
from backend.app.graph.graph_store import get_graph_store
from backend.app.ml.predictor import get_predictor
from backend.app.rag.rag_engine import get_rag_engine
from backend.app.services.audit import log_audit_event

logger = logging.getLogger(__name__)


def _parse_ts(val: str) -> datetime:
    try:
        dt = datetime.fromisoformat(str(val).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return datetime.now(timezone.utc)


def seed_users(db: Session) -> None:
    defaults = [
        ("analyst", "analyst@payguard.local", "Alex Rivera (Lead Fraud Analyst)", "analyst", "payguard-analyst"),
        ("admin", "admin@payguard.local", "Morgan Chen (Risk Ops Admin)", "admin", "payguard-admin"),
    ]
    for username, email, full_name, role, raw_pw in defaults:
        if not db.query(User).filter(User.username == username).first():
            db.add(
                User(
                    username=username,
                    email=email,
                    full_name=full_name,
                    role=role,
                    password_hash=hash_password(raw_pw),
                )
            )
    db.commit()


def seed_model_versions(db: Session) -> None:
    predictor = get_predictor()
    if not predictor.loaded:
        return
    report = predictor.evaluation_report
    best_name = report.get("best_model_by_pr_auc", "xgboost")
    for name, info in report.get("models", {}).items():
        exists = (
            db.query(ModelVersion)
            .filter(ModelVersion.model_name == name, ModelVersion.version == info["version"])
            .first()
        )
        m = info["metrics_optimal_threshold"]
        if exists:
            exists.is_active = name == best_name
            exists.metrics_json = m
            continue
        db.add(
            ModelVersion(
                model_name=name,
                version=info["version"],
                framework=info["framework"],
                is_active=(name == best_name),
                precision=m["precision"],
                recall=m["recall"],
                f1_score=m["f1"],
                roc_auc=m["roc_auc"],
                pr_auc=m["pr_auc"],
                optimal_threshold=info["optimal_threshold"],
                inference_latency_ms=info["inference_latency_ms"],
                metrics_json=m,
                trained_at=_parse_ts(report.get("trained_at", "")),
            )
        )
    db.commit()


def seed_transactions_and_graph(db: Session, max_rows: int = 850) -> int:
    settings = get_settings()
    graph = get_graph_store()
    predictor = get_predictor()

    existing_count = db.query(Transaction).count()
    if existing_count >= 100:
        # Ensure local graph mirror is hydrated from DB
        if graph.stats()["total_nodes"] == 0:
            rows = (
                db.query(Transaction)
                .order_by(Transaction.timestamp.desc())
                .limit(max_rows)
                .all()
            )
            preds_map: Dict[str, Prediction] = {}
            for p in (
                db.query(Prediction)
                .filter(Prediction.transaction_id.in_([r.id for r in rows]))
                .all()
            ):
                preds_map[p.transaction_id] = p
            for r in rows:
                pred = preds_map.get(r.id)
                graph.upsert_transaction(
                    {
                        "transaction_id": r.id,
                        "customer_id": r.customer_id,
                        "card_id": r.card_id,
                        "card_network": r.card_network,
                        "merchant_id": r.merchant_id,
                        "merchant_name": r.merchant_name,
                        "merchant_category": r.merchant_category,
                        "device_id": r.device_id,
                        "ip_address": r.ip_address,
                        "amount": r.amount,
                        "timestamp": r.timestamp.isoformat(),
                        "risk_score": pred.risk_score if pred else 0,
                        "risk_category": pred.risk_category if pred else "Low",
                        "fraud_probability": pred.fraud_probability if pred else 0.0,
                        "predicted_fraud": pred.predicted_fraud if pred else False,
                    }
                )
        return existing_count

    raw_csv = settings.data_dir_path / "raw" / "transactions_synthetic.csv"
    if not raw_csv.exists():
        logger.warning("Synthetic CSV not found at %s; skipping tx seed.", raw_csv)
        return 0

    df = pd.read_csv(raw_csv)
    # Grab recent 750 tx + up to 100 fraud-ring/high-risk tx so dashboard & graph are rich
    recent = df.tail(720)
    fraud_rings = df[df["fraud_scenario"].isin(["fraud_ring", "account_takeover", "velocity_burst"])].tail(130)
    subset = pd.concat([recent, fraud_rings]).drop_duplicates(subset=["transaction_id"]).sort_values("timestamp")
    records = subset.to_dict(orient="records")

    # Run REAL batch ML predictions (without SHAP during bulk seed for speed; SHAP computed on demand/investigations)
    preds = predictor.predict_batch(records, include_shap=False) if predictor.loaded else []

    for idx, rec in enumerate(records):
        tid = str(rec["transaction_id"])
        tx_obj = Transaction(
            id=tid,
            timestamp=_parse_ts(str(rec["timestamp"])),
            customer_id=str(rec["customer_id"]),
            card_id=str(rec["card_id"]),
            card_network=str(rec.get("card_network", "Visa")),
            merchant_id=str(rec["merchant_id"]),
            merchant_name=str(rec["merchant_name"]),
            merchant_category=str(rec["merchant_category"]),
            device_id=str(rec["device_id"]),
            ip_address=str(rec["ip_address"]),
            amount=float(rec["amount"]),
            hour=int(rec["hour"]),
            day_of_week=int(rec["day_of_week"]),
            is_online=int(rec["is_online"]),
            tx_frequency_24h=int(rec["tx_frequency_24h"]),
            time_since_prev_tx_min=None if pd.isna(rec.get("time_since_prev_tx_min")) else float(rec["time_since_prev_tx_min"]),
            geo_distance_km=None if pd.isna(rec.get("geo_distance_km")) else float(rec["geo_distance_km"]),
            device_consistency=int(rec["device_consistency"]),
            customer_avg_amount=float(rec["customer_avg_amount"]),
            customer_std_amount=float(rec["customer_std_amount"]),
            ip_account_count_prior=int(rec.get("ip_account_count_prior", 0)),
            device_account_count_prior=int(rec.get("device_account_count_prior", 0)),
            ground_truth_fraud=int(rec["is_fraud"]) if not pd.isna(rec.get("is_fraud")) else None,
            fraud_scenario=str(rec.get("fraud_scenario", "legitimate")),
            is_synthetic=True,
        )
        db.add(tx_obj)
        pred_data = preds[idx] if idx < len(preds) else None
        if pred_data:
            db.add(
                Prediction(
                    transaction_id=tid,
                    model_name=pred_data["model_name"],
                    model_version=pred_data["model_version"],
                    fraud_probability=pred_data["fraud_probability"],
                    risk_score=pred_data["risk_score"],
                    risk_category=pred_data["risk_category"],
                    predicted_fraud=pred_data["predicted_fraud"],
                    threshold_used=pred_data["threshold_used"],
                    latency_ms=pred_data["latency_ms"],
                    top_features_json=[],
                    shap_explanation_json={},
                )
            )
        graph.upsert_transaction(
            {
                **rec,
                "risk_score": pred_data["risk_score"] if pred_data else 0,
                "risk_category": pred_data["risk_category"] if pred_data else "Low",
                "fraud_probability": pred_data["fraud_probability"] if pred_data else 0.0,
                "predicted_fraud": pred_data["predicted_fraud"] if pred_data else False,
            }
        )

    db.commit()
    logger.info("Seeded %d real-scored transactions into DB & graph.", len(records))
    return len(records)


def seed_sample_investigations(db: Session) -> None:
    if db.query(Investigation).count() > 0:
        return
    predictor = get_predictor()
    if not predictor.loaded:
        return

    # Pick 2 interesting high-risk transactions (e.g. a fraud_ring and an account_takeover)
    picks = (
        db.query(Transaction)
        .join(Prediction, Prediction.transaction_id == Transaction.id)
        .filter(Prediction.risk_score >= 75)
        .order_by(Prediction.risk_score.desc(), Transaction.amount.desc())
        .limit(2)
        .all()
    )
    for tx in picks:
        tx_dict = {
            "transaction_id": tx.id,
            "timestamp": tx.timestamp.isoformat(),
            "customer_id": tx.customer_id,
            "card_id": tx.card_id,
            "card_network": tx.card_network,
            "merchant_id": tx.merchant_id,
            "merchant_name": tx.merchant_name,
            "merchant_category": tx.merchant_category,
            "device_id": tx.device_id,
            "ip_address": tx.ip_address,
            "amount": tx.amount,
            "hour": tx.hour,
            "day_of_week": tx.day_of_week,
            "is_online": tx.is_online,
            "tx_frequency_24h": tx.tx_frequency_24h,
            "time_since_prev_tx_min": tx.time_since_prev_tx_min,
            "geo_distance_km": tx.geo_distance_km,
            "device_consistency": tx.device_consistency,
            "customer_avg_amount": tx.customer_avg_amount,
            "customer_std_amount": tx.customer_std_amount,
            "ip_account_count_prior": tx.ip_account_count_prior,
            "device_account_count_prior": tx.device_account_count_prior,
        }
        pred = predictor.predict_one(tx_dict, include_shap=True)
        # Update existing prediction with full SHAP explanation
        existing_pred = (
            db.query(Prediction)
            .filter(Prediction.transaction_id == tx.id)
            .order_by(Prediction.created_at.desc())
            .first()
        )
        if existing_pred:
            existing_pred.top_features_json = pred["top_contributing_features"]
            existing_pred.shap_explanation_json = pred["shap_explanation"] or {}

        result = run_investigation(tx_dict, pred, deep_investigation=True)
        inv = Investigation(
            id=result["investigation_id"],
            transaction_id=tx.id,
            status=result["status"],
            llm_mode=result["llm_mode"],
            final_risk_level=result["final_risk_level"],
            final_risk_score=result["final_risk_score"],
            confidence=result["confidence"],
            human_review_required=result["human_review_required"],
            final_report_md=result["final_report_md"],
            summary_json=result["summary"],
            trace_json=result["trace"],
            created_by="system_bootstrap",
            total_duration_ms=result["total_duration_ms"],
        )
        db.add(inv)
        for f in result["findings"]:
            db.add(
                InvestigationFinding(
                    investigation_id=result["investigation_id"],
                    agent_name=f["agent_name"],
                    finding_type=f["finding_type"],
                    severity=f["severity"],
                    summary=f["summary"],
                    evidence_json=f["evidence"],
                )
            )
        db.commit()
        log_audit_event(
            db,
            actor="system_bootstrap",
            action="investigation_created",
            entity_type="investigation",
            entity_id=result["investigation_id"],
            details={"transaction_id": tx.id, "risk_level": result["final_risk_level"]},
        )


def run_full_bootstrap(db: Session, build_rag: bool = True) -> None:
    init_db()
    seed_users(db)
    seed_model_versions(db)
    seed_transactions_and_graph(db)
    if build_rag:
        get_rag_engine()
    seed_sample_investigations(db)
