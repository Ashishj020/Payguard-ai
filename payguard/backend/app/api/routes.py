from __future__ import annotations

import logging
import random
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, WebSocket, WebSocketDisconnect, status
from sqlalchemy import asc, desc, func, or_
from sqlalchemy.orm import Session

from backend.app.agents.investigation_graph import run_investigation
from backend.app.core.config import get_settings
from backend.app.core.security import (
    create_access_token,
    get_current_user_optional,
    require_authenticated_user,
    verify_password,
)
from backend.app.database.models import (
    AuditLog,
    Investigation,
    InvestigationFinding,
    ModelVersion,
    Prediction,
    Transaction,
    User,
)
from backend.app.database.session import get_db, get_db_mode
from backend.app.graph.graph_store import get_graph_store
from backend.app.ml.data_generator import CATEGORY_PARAMS, MERCHANT_CATEGORIES
from backend.app.ml.predictor import get_predictor
from backend.app.rag.rag_engine import get_rag_engine
from backend.app.schemas.api_schemas import (
    BatchPredictRequest,
    HumanReviewDecisionRequest,
    LoginRequest,
    StartInvestigationRequest,
    TokenResponse,
    TransactionInput,
)
from backend.app.services.audit import log_audit_event
from backend.app.services.cache import get_cache
from backend.app.services.ws_manager import ws_manager

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")


def _tx_to_dict(tx: Transaction, pred: Optional[Prediction] = None) -> Dict[str, Any]:
    return {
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
        "amount": round(float(tx.amount), 2),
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
        "ground_truth_fraud": tx.ground_truth_fraud,
        "fraud_scenario": tx.fraud_scenario,
        "is_synthetic": tx.is_synthetic,
        "fraud_probability": round(float(pred.fraud_probability), 5) if pred else None,
        "risk_score": int(pred.risk_score) if pred else None,
        "risk_category": pred.risk_category if pred else None,
        "predicted_fraud": bool(pred.predicted_fraud) if pred else None,
        "model_name": pred.model_name if pred else None,
        "model_version": pred.model_version if pred else None,
        "threshold_used": pred.threshold_used if pred else None,
        "latency_ms": pred.latency_ms if pred else None,
        "top_contributing_features": pred.top_features_json if pred else [],
        "shap_explanation": pred.shap_explanation_json if pred else {},
    }


def _persist_tx_and_prediction(
    db: Session,
    tx_payload: Dict[str, Any],
    pred: Dict[str, Any],
) -> Transaction:
    tid = str(tx_payload["transaction_id"])
    ts_raw = tx_payload.get("timestamp")
    try:
        ts = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00")) if ts_raw else datetime.now(timezone.utc)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
    except Exception:
        ts = datetime.now(timezone.utc)

    tx = db.query(Transaction).filter(Transaction.id == tid).first()
    if not tx:
        tx = Transaction(
            id=tid,
            timestamp=ts,
            customer_id=str(tx_payload.get("customer_id", "CUST_0001")),
            card_id=str(tx_payload.get("card_id") or f"CARD_{tx_payload.get('customer_id', '0001')}"),
            card_network=str(tx_payload.get("card_network", "Visa")),
            merchant_id=str(tx_payload.get("merchant_id", "MERCH_001")),
            merchant_name=str(tx_payload.get("merchant_name", "Merchant")),
            merchant_category=str(tx_payload.get("merchant_category", "retail")),
            device_id=str(tx_payload.get("device_id", "DEV_UNKNOWN")),
            ip_address=str(tx_payload.get("ip_address", "203.0.113.1")),
            amount=float(tx_payload["amount"]),
            hour=int(tx_payload.get("hour", ts.hour)),
            day_of_week=int(tx_payload.get("day_of_week", ts.weekday())),
            is_online=int(tx_payload.get("is_online", 1)),
            tx_frequency_24h=int(tx_payload.get("tx_frequency_24h", 1)),
            time_since_prev_tx_min=tx_payload.get("time_since_prev_tx_min"),
            geo_distance_km=tx_payload.get("geo_distance_km"),
            device_consistency=int(tx_payload.get("device_consistency", 1)),
            customer_avg_amount=float(tx_payload.get("customer_avg_amount", 95.0)),
            customer_std_amount=float(tx_payload.get("customer_std_amount", 45.0)),
            ip_account_count_prior=int(tx_payload.get("ip_account_count_prior", 0)),
            device_account_count_prior=int(tx_payload.get("device_account_count_prior", 0)),
            fraud_scenario=tx_payload.get("fraud_scenario"),
            is_synthetic=bool(tx_payload.get("is_synthetic", True)),
        )
        db.add(tx)
        db.flush()

    db.add(
        Prediction(
            transaction_id=tid,
            model_name=pred["model_name"],
            model_version=pred["model_version"],
            fraud_probability=pred["fraud_probability"],
            risk_score=pred["risk_score"],
            risk_category=pred["risk_category"],
            predicted_fraud=pred["predicted_fraud"],
            threshold_used=pred["threshold_used"],
            latency_ms=pred["latency_ms"],
            top_features_json=pred.get("top_contributing_features", []),
            shap_explanation_json=pred.get("shap_explanation") or {},
        )
    )
    db.commit()

    # Update graph mirror / Neo4j
    get_graph_store().upsert_transaction({**tx_payload, **pred, "transaction_id": tid})
    get_cache().invalidate_prefix("dashboard_summary")
    return tx


# ---- Health & Auth ----

@router.get("/health")
def health_check() -> Dict[str, Any]:
    settings = get_settings()
    predictor = get_predictor()
    graph = get_graph_store()
    rag = get_rag_engine()
    cache = get_cache()
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "environment": settings.APP_ENV,
        "services": {
            "database": get_db_mode(),
            "cache": cache.backend_mode,
            "knowledge_graph": graph.backend_mode,
            "rag_engine": rag.backend_mode,
            "vector_store": rag.vector_store_type,
            "ml_models_loaded": predictor.loaded,
            "ml_version": predictor.version,
            "gemini_configured": settings.has_gemini_key,
            "llm_mode": f"gemini ({settings.GEMINI_MODEL})" if settings.has_gemini_key else "deterministic_fallback",
            "auth_required": settings.AUTH_REQUIRED,
            "ws_clients": ws_manager.client_count,
        },
    }


@router.post("/auth/login", response_model=TokenResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> TokenResponse:
    user = db.query(User).filter(User.username == payload.username).first()
    if not user or not user.is_active or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials.")
    token = create_access_token(subject=user.username, role=user.role)
    log_audit_event(db, actor=user.username, action="user_login", entity_type="user", entity_id=str(user.id))
    return TokenResponse(
        access_token=token,
        username=user.username,
        role=user.role,
        full_name=user.full_name,
    )


@router.get("/auth/me")
def get_me(user: Dict[str, Any] = Depends(get_current_user_optional)) -> Dict[str, Any]:
    return user


# ---- Transactions & Predictions ----

@router.post("/transactions/predict")
async def predict_transaction(
    payload: TransactionInput,
    db: Session = Depends(get_db),
    user: Dict[str, Any] = Depends(require_authenticated_user),
) -> Dict[str, Any]:
    predictor = get_predictor()
    now = datetime.now(timezone.utc)
    tx_dict = payload.model_dump()
    tx_dict["transaction_id"] = tx_dict.get("transaction_id") or f"TXN_{uuid.uuid4().hex[:8].upper()}"
    tx_dict["timestamp"] = tx_dict.get("timestamp") or now.isoformat()
    tx_dict["hour"] = tx_dict["hour"] if tx_dict.get("hour") is not None else now.hour
    tx_dict["day_of_week"] = tx_dict["day_of_week"] if tx_dict.get("day_of_week") is not None else now.weekday()
    tx_dict["card_id"] = tx_dict.get("card_id") or f"CARD_{tx_dict['customer_id']}"
    tx_dict["is_synthetic"] = True

    try:
        pred = predictor.predict_one(
            tx_dict,
            model_name=payload.model_name,
            threshold=payload.threshold,
            include_shap=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if payload.persist:
        _persist_tx_and_prediction(db, tx_dict, pred)
        log_audit_event(
            db,
            actor=user["username"],
            action="transaction_predicted",
            entity_type="transaction",
            entity_id=tx_dict["transaction_id"],
            details={"risk_score": pred["risk_score"], "model": pred["model_name"]},
        )

    event_payload = {**tx_dict, **pred}
    await ws_manager.broadcast("new_prediction", event_payload)
    return {"transaction": tx_dict, "prediction": pred}


@router.post("/transactions/batch-predict")
async def batch_predict_transactions(
    payload: BatchPredictRequest,
    db: Session = Depends(get_db),
    user: Dict[str, Any] = Depends(require_authenticated_user),
) -> Dict[str, Any]:
    predictor = get_predictor()
    now = datetime.now(timezone.utc)
    tx_list: List[Dict[str, Any]] = []
    for item in payload.transactions:
        d = item.model_dump()
        d["transaction_id"] = d.get("transaction_id") or f"TXN_{uuid.uuid4().hex[:8].upper()}"
        d["timestamp"] = d.get("timestamp") or now.isoformat()
        d["hour"] = d["hour"] if d.get("hour") is not None else now.hour
        d["day_of_week"] = d["day_of_week"] if d.get("day_of_week") is not None else now.weekday()
        d["card_id"] = d.get("card_id") or f"CARD_{d['customer_id']}"
        d["is_synthetic"] = True
        tx_list.append(d)

    preds = predictor.predict_batch(
        tx_list,
        model_name=payload.model_name,
        threshold=payload.threshold,
        include_shap=payload.include_shap,
    )
    flagged = sum(1 for p in preds if p["predicted_fraud"])
    log_audit_event(
        db,
        actor=user["username"],
        action="batch_predicted",
        entity_type="prediction_batch",
        details={"count": len(preds), "flagged": flagged, "model": preds[0]["model_name"] if preds else None},
    )
    return {
        "count": len(preds),
        "flagged_count": flagged,
        "predictions": preds,
    }


@router.post("/transactions/simulate")
async def simulate_transaction(
    risk_profile: str = Query("random", pattern="^(random|low|high|ring)$"),
    db: Session = Depends(get_db),
    user: Dict[str, Any] = Depends(get_current_user_optional),
) -> Dict[str, Any]:
    """Generate a live synthetic transaction for real-time WebSocket dashboard demos."""
    now = datetime.now(timezone.utc)
    rng = random.Random()
    if risk_profile == "random":
        risk_profile = rng.choices(["low", "high", "ring"], weights=[0.58, 0.24, 0.18])[0]

    cust_id = f"CUST_{rng.randint(1, 740):04d}"
    if risk_profile == "ring":
        cat = rng.choice(["crypto", "gift_cards", "electronics", "wire_transfer"])
        amount = round(rng.uniform(850, 4200), 2)
        device_id = f"DEV_RING_{rng.randint(0, 9):03d}"
        ip_address = f"198.51.100.{10 + rng.randint(0, 5) * 7}"
        tx_dict = {
            "transaction_id": f"TXN_SIM_{uuid.uuid4().hex[:6].upper()}",
            "timestamp": now.isoformat(),
            "customer_id": cust_id,
            "card_id": f"CARD_{cust_id[5:]}",
            "card_network": rng.choice(["Visa", "Mastercard"]),
            "merchant_id": f"MERCH_{rng.choice([0, 13, 26, 39]):03d}",
            "merchant_name": f"Nova {cat.replace('_', ' ').title()} Hub",
            "merchant_category": cat,
            "device_id": device_id,
            "ip_address": ip_address,
            "amount": amount,
            "hour": rng.choice([0, 1, 2, 3, 23]),
            "day_of_week": now.weekday(),
            "is_online": 1,
            "tx_frequency_24h": rng.randint(5, 11),
            "time_since_prev_tx_min": round(rng.uniform(0.8, 7.5), 1),
            "geo_distance_km": round(rng.uniform(350, 2900), 1),
            "device_consistency": 0,
            "customer_avg_amount": round(rng.uniform(65, 140), 2),
            "customer_std_amount": round(rng.uniform(25, 55), 2),
            "ip_account_count_prior": rng.randint(3, 6),
            "device_account_count_prior": rng.randint(3, 6),
            "fraud_scenario": "simulated_fraud_ring",
            "is_synthetic": True,
        }
    elif risk_profile == "high":
        cat = rng.choice(["electronics", "jewelry", "crypto", "gift_cards"])
        amount = round(rng.uniform(920, 4800), 2)
        tx_dict = {
            "transaction_id": f"TXN_SIM_{uuid.uuid4().hex[:6].upper()}",
            "timestamp": now.isoformat(),
            "customer_id": cust_id,
            "card_id": f"CARD_{cust_id[5:]}",
            "card_network": rng.choice(["Visa", "Mastercard", "Amex"]),
            "merchant_id": f"MERCH_{rng.randint(1, 150):03d}",
            "merchant_name": f"Vertex {cat.replace('_', ' ').title()} Direct",
            "merchant_category": cat,
            "device_id": f"DEV_ATO_{rng.randint(1000, 9999)}",
            "ip_address": f"192.0.2.{rng.randint(10, 240)}",
            "amount": amount,
            "hour": rng.choice([1, 2, 3, 4]),
            "day_of_week": now.weekday(),
            "is_online": 1,
            "tx_frequency_24h": rng.randint(4, 9),
            "time_since_prev_tx_min": round(rng.uniform(1.2, 12.0), 1),
            "geo_distance_km": round(rng.uniform(650, 3800), 1),
            "device_consistency": 0,
            "customer_avg_amount": round(rng.uniform(70, 160), 2),
            "customer_std_amount": round(rng.uniform(30, 60), 2),
            "ip_account_count_prior": rng.randint(0, 2),
            "device_account_count_prior": 0,
            "fraud_scenario": "simulated_ato",
            "is_synthetic": True,
        }
    else:
        cat = rng.choice(["grocery", "dining", "pharmacy", "utilities", "retail"])
        params = CATEGORY_PARAMS[cat]
        avg_amt = round(max(25, rng.gauss(params["mean"], params["std"] * 0.4)), 2)
        tx_dict = {
            "transaction_id": f"TXN_SIM_{uuid.uuid4().hex[:6].upper()}",
            "timestamp": now.isoformat(),
            "customer_id": cust_id,
            "card_id": f"CARD_{cust_id[5:]}",
            "card_network": rng.choice(["Visa", "Mastercard", "Discover"]),
            "merchant_id": f"MERCH_{rng.randint(1, 150):03d}",
            "merchant_name": f"Harbor {cat.title()} Market",
            "merchant_category": cat,
            "device_id": f"DEV_{cust_id[5:]}_A",
            "ip_address": f"203.0.{rng.randint(1, 240)}.{rng.randint(2, 240)}",
            "amount": round(max(6.0, rng.gauss(avg_amt, 22)), 2),
            "hour": rng.randint(8, 21),
            "day_of_week": now.weekday(),
            "is_online": 1 if rng.random() < params["online_prob"] else 0,
            "tx_frequency_24h": rng.randint(1, 3),
            "time_since_prev_tx_min": round(rng.uniform(45, 720), 1),
            "geo_distance_km": round(rng.uniform(0.5, 22.0), 1),
            "device_consistency": 1,
            "customer_avg_amount": avg_amt,
            "customer_std_amount": round(max(15, params["std"] * 0.6), 2),
            "ip_account_count_prior": 0,
            "device_account_count_prior": 0,
            "fraud_scenario": "legitimate",
            "is_synthetic": True,
        }

    pred = get_predictor().predict_one(tx_dict, include_shap=True)
    _persist_tx_and_prediction(db, tx_dict, pred)
    event_data = {**tx_dict, **pred}
    await ws_manager.broadcast("new_prediction", event_data)
    return {"transaction": tx_dict, "prediction": pred}


@router.get("/transactions")
def list_transactions(
    search: Optional[str] = Query(None),
    risk_category: Optional[str] = Query(None),
    merchant_category: Optional[str] = Query(None),
    flagged_only: bool = Query(False),
    sort_by: str = Query("timestamp"),
    sort_dir: str = Query("desc", pattern="^(asc|desc)$"),
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=100),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    # Join latest prediction per transaction
    latest_pred_sub = (
        db.query(Prediction.transaction_id, func.max(Prediction.id).label("max_id"))
        .group_by(Prediction.transaction_id)
        .subquery()
    )
    query = (
        db.query(Transaction, Prediction)
        .outerjoin(latest_pred_sub, latest_pred_sub.c.transaction_id == Transaction.id)
        .outerjoin(Prediction, Prediction.id == latest_pred_sub.c.max_id)
    )

    if search:
        like = f"%{search.strip()}%"
        query = query.filter(
            or_(
                Transaction.id.ilike(like),
                Transaction.customer_id.ilike(like),
                Transaction.merchant_name.ilike(like),
                Transaction.merchant_category.ilike(like),
                Transaction.device_id.ilike(like),
                Transaction.ip_address.ilike(like),
            )
        )
    if risk_category and risk_category != "All":
        query = query.filter(Prediction.risk_category == risk_category)
    if merchant_category and merchant_category != "All":
        query = query.filter(Transaction.merchant_category == merchant_category)
    if flagged_only:
        query = query.filter(Prediction.predicted_fraud.is_(True))

    total = query.count()

    sort_map = {
        "timestamp": Transaction.timestamp,
        "amount": Transaction.amount,
        "risk_score": Prediction.risk_score,
        "fraud_probability": Prediction.fraud_probability,
        "merchant_category": Transaction.merchant_category,
    }
    col = sort_map.get(sort_by, Transaction.timestamp)
    order_fn = desc if sort_dir == "desc" else asc
    rows = query.order_by(order_fn(col)).offset((page - 1) * page_size).limit(page_size).all()

    return {
        "items": [_tx_to_dict(tx, pred) for tx, pred in rows],
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": max(1, (total + page_size - 1) // page_size),
        "available_categories": MERCHANT_CATEGORIES,
    }


@router.get("/transactions/{tx_id}")
def get_transaction_detail(tx_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    tx = db.query(Transaction).filter(Transaction.id == tx_id).first()
    if not tx:
        raise HTTPException(status_code=404, detail=f"Transaction '{tx_id}' not found.")
    pred = (
        db.query(Prediction)
        .filter(Prediction.transaction_id == tx_id)
        .order_by(Prediction.id.desc())
        .first()
    )

    # Lazily compute and persist REAL SHAP explanation if not yet stored
    if pred and (not pred.shap_explanation_json or not pred.shap_explanation_json.get("top_features")):
        predictor = get_predictor()
        if predictor.loaded:
            tx_d = _tx_to_dict(tx, pred)
            fresh = predictor.predict_one(tx_d, model_name=pred.model_name, include_shap=True)
            pred.top_features_json = fresh["top_contributing_features"]
            pred.shap_explanation_json = fresh["shap_explanation"] or {}
            db.commit()

    invs = (
        db.query(Investigation)
        .filter(Investigation.transaction_id == tx_id)
        .order_by(Investigation.created_at.desc())
        .all()
    )
    return {
        **_tx_to_dict(tx, pred),
        "investigations": [
            {
                "id": inv.id,
                "status": inv.status,
                "final_risk_level": inv.final_risk_level,
                "final_risk_score": inv.final_risk_score,
                "llm_mode": inv.llm_mode,
                "created_at": inv.created_at.isoformat(),
            }
            for inv in invs
        ],
    }


# ---- Investigations (LangGraph 5-Agent Workflow) ----

@router.post("/investigations")
async def create_investigation(
    payload: StartInvestigationRequest,
    db: Session = Depends(get_db),
    user: Dict[str, Any] = Depends(require_authenticated_user),
) -> Dict[str, Any]:
    tx = db.query(Transaction).filter(Transaction.id == payload.transaction_id).first()
    if not tx:
        raise HTTPException(status_code=404, detail=f"Transaction '{payload.transaction_id}' not found.")

    predictor = get_predictor()
    tx_dict = _tx_to_dict(tx)
    pred = predictor.predict_one(tx_dict, model_name=payload.model_name, include_shap=True)

    # Save fresh prediction with full SHAP
    db.add(
        Prediction(
            transaction_id=tx.id,
            model_name=pred["model_name"],
            model_version=pred["model_version"],
            fraud_probability=pred["fraud_probability"],
            risk_score=pred["risk_score"],
            risk_category=pred["risk_category"],
            predicted_fraud=pred["predicted_fraud"],
            threshold_used=pred["threshold_used"],
            latency_ms=pred["latency_ms"],
            top_features_json=pred["top_contributing_features"],
            shap_explanation_json=pred["shap_explanation"] or {},
        )
    )
    db.commit()

    result = run_investigation(tx_dict, pred, deep_investigation=payload.deep_investigation)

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
        created_by=user["username"],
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
        actor=user["username"],
        action="investigation_created",
        entity_type="investigation",
        entity_id=inv.id,
        details={
            "transaction_id": tx.id,
            "final_risk_score": inv.final_risk_score,
            "llm_mode": inv.llm_mode,
        },
    )
    get_cache().invalidate_prefix("dashboard_summary")
    await ws_manager.broadcast(
        "investigation_completed",
        {
            "investigation_id": inv.id,
            "transaction_id": tx.id,
            "final_risk_level": inv.final_risk_level,
            "final_risk_score": inv.final_risk_score,
            "llm_mode": inv.llm_mode,
        },
    )
    return _serialize_investigation(inv, result["findings"], prediction=pred)


def _serialize_investigation(
    inv: Investigation,
    findings: List[Any],
    prediction: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    out_findings = []
    for f in findings:
        if isinstance(f, dict):
            out_findings.append(f)
        else:
            out_findings.append(
                {
                    "agent_name": f.agent_name,
                    "finding_type": f.finding_type,
                    "severity": f.severity,
                    "summary": f.summary,
                    "evidence": f.evidence_json,
                }
            )
    return {
        "id": inv.id,
        "transaction_id": inv.transaction_id,
        "status": inv.status,
        "llm_mode": inv.llm_mode,
        "final_risk_level": inv.final_risk_level,
        "final_risk_score": inv.final_risk_score,
        "confidence": inv.confidence,
        "human_review_required": inv.human_review_required,
        "human_review_decision": inv.human_review_decision,
        "human_reviewer": inv.human_reviewer,
        "human_review_notes": inv.human_review_notes,
        "final_report_md": inv.final_report_md,
        "summary": inv.summary_json,
        "findings": out_findings,
        "trace": inv.trace_json,
        "created_by": inv.created_by,
        "total_duration_ms": inv.total_duration_ms,
        "created_at": inv.created_at.isoformat(),
        "prediction": prediction,
    }


@router.get("/investigations")
def list_investigations(limit: int = Query(30, ge=1, le=100), db: Session = Depends(get_db)) -> Dict[str, Any]:
    invs = db.query(Investigation).order_by(Investigation.created_at.desc()).limit(limit).all()
    return {
        "items": [
            {
                "id": inv.id,
                "transaction_id": inv.transaction_id,
                "status": inv.status,
                "llm_mode": inv.llm_mode,
                "final_risk_level": inv.final_risk_level,
                "final_risk_score": inv.final_risk_score,
                "confidence": inv.confidence,
                "human_review_required": inv.human_review_required,
                "human_review_decision": inv.human_review_decision,
                "total_duration_ms": inv.total_duration_ms,
                "created_at": inv.created_at.isoformat(),
            }
            for inv in invs
        ]
    }


@router.get("/investigations/{inv_id}")
def get_investigation(inv_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    inv = db.query(Investigation).filter(Investigation.id == inv_id).first()
    if not inv:
        raise HTTPException(status_code=404, detail=f"Investigation '{inv_id}' not found.")
    findings = db.query(InvestigationFinding).filter(InvestigationFinding.investigation_id == inv_id).all()
    pred = (
        db.query(Prediction)
        .filter(Prediction.transaction_id == inv.transaction_id)
        .order_by(Prediction.id.desc())
        .first()
    )
    pred_dict = None
    if pred:
        pred_dict = {
            "fraud_probability": pred.fraud_probability,
            "risk_score": pred.risk_score,
            "risk_category": pred.risk_category,
            "model_name": pred.model_name,
            "model_version": pred.model_version,
            "shap_explanation": pred.shap_explanation_json,
        }
    return _serialize_investigation(inv, findings, prediction=pred_dict)


@router.get("/investigations/{inv_id}/trace")
def get_investigation_trace(inv_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    inv = db.query(Investigation).filter(Investigation.id == inv_id).first()
    if not inv:
        raise HTTPException(status_code=404, detail=f"Investigation '{inv_id}' not found.")
    return {
        "investigation_id": inv.id,
        "transaction_id": inv.transaction_id,
        "status": inv.status,
        "llm_mode": inv.llm_mode,
        "total_duration_ms": inv.total_duration_ms,
        "trace": inv.trace_json,
    }


@router.post("/investigations/{inv_id}/review")
def submit_human_review(
    inv_id: str,
    payload: HumanReviewDecisionRequest,
    db: Session = Depends(get_db),
    user: Dict[str, Any] = Depends(require_authenticated_user),
) -> Dict[str, Any]:
    inv = db.query(Investigation).filter(Investigation.id == inv_id).first()
    if not inv:
        raise HTTPException(status_code=404, detail=f"Investigation '{inv_id}' not found.")
    inv.human_review_decision = payload.decision
    inv.human_reviewer = user["username"]
    inv.human_review_notes = payload.notes
    inv.status = "reviewed"
    db.commit()
    log_audit_event(
        db,
        actor=user["username"],
        action="human_review_submitted",
        entity_type="investigation",
        entity_id=inv.id,
        details={"decision": payload.decision, "notes": payload.notes[:200]},
    )
    return {
        "id": inv.id,
        "status": inv.status,
        "human_review_decision": inv.human_review_decision,
        "human_reviewer": inv.human_reviewer,
        "human_review_notes": inv.human_review_notes,
    }


# ---- Models & Evaluation ----

@router.get("/models")
def list_models(db: Session = Depends(get_db)) -> Dict[str, Any]:
    predictor = get_predictor()
    rows = db.query(ModelVersion).order_by(ModelVersion.pr_auc.desc()).all()
    return {
        "active_model": predictor.default_model_name,
        "version": predictor.version,
        "models": [
            {
                "model_name": r.model_name,
                "version": r.version,
                "framework": r.framework,
                "is_active": r.is_active,
                "precision": r.precision,
                "recall": r.recall,
                "f1_score": r.f1_score,
                "roc_auc": r.roc_auc,
                "pr_auc": r.pr_auc,
                "optimal_threshold": r.optimal_threshold,
                "inference_latency_ms": r.inference_latency_ms,
                "trained_at": r.trained_at.isoformat(),
            }
            for r in rows
        ],
    }


@router.get("/models/evaluation")
def get_models_evaluation() -> Dict[str, Any]:
    predictor = get_predictor()
    if not predictor.loaded:
        raise HTTPException(status_code=503, detail="ML models not trained yet.")
    return predictor.evaluation_report


@router.get("/models/metrics")
def get_models_metrics() -> Dict[str, Any]:
    predictor = get_predictor()
    if not predictor.loaded:
        raise HTTPException(status_code=503, detail="ML models not trained yet.")
    report = predictor.evaluation_report
    summary = []
    for name, info in report.get("models", {}).items():
        summary.append(
            {
                "model_name": name,
                "display_name": info["display_name"],
                "framework": info["framework"],
                "version": info["version"],
                "optimal_threshold": info["optimal_threshold"],
                "inference_latency_ms": info["inference_latency_ms"],
                "train_time_s": info["train_time_s"],
                "metrics": info["metrics_optimal_threshold"],
                "metrics_default_0_5": info["metrics_default_threshold"],
            }
        )
    return {
        "best_model_by_pr_auc": report.get("best_model_by_pr_auc"),
        "split_sizes": report.get("split_sizes"),
        "smote_ablation": report.get("smote_ablation"),
        "models": summary,
    }


# ---- RAG Knowledge Base ----

@router.get("/knowledge/search")
def search_knowledge(
    q: str = Query(..., min_length=2, max_length=500),
    top_k: int = Query(4, ge=1, le=10),
    synthesize: bool = Query(True),
) -> Dict[str, Any]:
    rag = get_rag_engine()
    res = rag.search(q, top_k=top_k)
    if synthesize:
        res["synthesis"] = rag.synthesize_answer(q, res["results"])
    return res


@router.get("/knowledge/documents")
def list_knowledge_documents() -> Dict[str, Any]:
    rag = get_rag_engine()
    return {
        "backend_mode": rag.backend_mode,
        "vector_store": rag.vector_store_type,
        "total_documents": len(rag.documents),
        "total_chunks": len(rag.chunks),
        "documents": rag.list_documents(),
    }


@router.get("/knowledge/evaluation")
def get_rag_evaluation(k: int = Query(4, ge=1, le=8)) -> Dict[str, Any]:
    rag = get_rag_engine()
    return rag.evaluate(k=k)


# ---- Knowledge Graph ----

@router.get("/graph/entity/{entity_id}")
def get_graph_entity(entity_id: str, depth: int = Query(2, ge=1, le=3)) -> Dict[str, Any]:
    return get_graph_store().get_entity_subgraph(entity_id, depth=depth)


@router.get("/graph/clusters")
def get_graph_clusters(limit: int = Query(10, ge=1, le=25)) -> Dict[str, Any]:
    store = get_graph_store()
    return {
        "backend_mode": store.backend_mode,
        "stats": store.stats(),
        "clusters": store.find_suspicious_clusters(limit=limit),
        "disclaimer": "Shared devices or IPs are investigative signals, not proof of fraud.",
    }


@router.get("/graph/stats")
def get_graph_stats() -> Dict[str, Any]:
    return get_graph_store().stats()


# ---- Dashboard Summary & Audit Logs ----

@router.get("/dashboard/summary")
def get_dashboard_summary(db: Session = Depends(get_db)) -> Dict[str, Any]:
    cache = get_cache()
    cached = cache.get_json("dashboard_summary_v1")
    if cached:
        return cached

    latest_pred_sub = (
        db.query(Prediction.transaction_id, func.max(Prediction.id).label("max_id"))
        .group_by(Prediction.transaction_id)
        .subquery()
    )
    rows = (
        db.query(Transaction, Prediction)
        .outerjoin(latest_pred_sub, latest_pred_sub.c.transaction_id == Transaction.id)
        .outerjoin(Prediction, Prediction.id == latest_pred_sub.c.max_id)
        .all()
    )

    total_tx = len(rows)
    flagged_tx = 0
    high_or_crit = 0
    total_amt = 0.0
    risk_buckets = {"Low": 0, "Medium": 0, "High": 0, "Critical": 0}
    daily_buckets: Dict[str, Dict[str, Any]] = {}
    recent_suspicious: List[Dict[str, Any]] = []

    for tx, pred in rows:
        total_amt += float(tx.amount)
        cat = pred.risk_category if pred else "Low"
        risk_buckets[cat] = risk_buckets.get(cat, 0) + 1
        is_flagged = bool(pred.predicted_fraud) if pred else False
        if is_flagged:
            flagged_tx += 1
        if cat in ("High", "Critical"):
            high_or_crit += 1
        day_key = tx.timestamp.strftime("%Y-%m-%d")
        bucket = daily_buckets.setdefault(day_key, {"date": day_key, "total": 0, "flagged": 0, "volume": 0.0})
        bucket["total"] += 1
        if is_flagged:
            bucket["flagged"] += 1
        bucket["volume"] = round(bucket["volume"] + float(tx.amount), 2)

    sorted_susp = sorted(
        [x for x in rows if x[1] and x[1].risk_score >= 55],
        key=lambda pair: (pair[0].timestamp, pair[1].risk_score),
        reverse=True,
    )[:12]
    for tx, pred in sorted_susp:
        recent_suspicious.append(_tx_to_dict(tx, pred))

    inv_count = db.query(Investigation).count()
    pending_reviews = db.query(Investigation).filter(Investigation.status == "awaiting_human_review").count()

    settings = get_settings()
    summary = {
        "kpis": {
            "transactions_processed": total_tx,
            "transactions_flagged": flagged_tx,
            "high_risk_transactions": high_or_crit,
            "fraud_rate": round((flagged_tx / total_tx) * 100.0, 2) if total_tx else 0.0,
            "avg_transaction_value": round(total_amt / total_tx, 2) if total_tx else 0.0,
            "investigations_total": inv_count,
            "pending_human_reviews": pending_reviews,
        },
        "risk_distribution": [
            {"category": k, "count": v} for k, v in risk_buckets.items()
        ],
        "volume_timeline": [daily_buckets[k] for k in sorted(daily_buckets.keys())][-16:],
        "recent_suspicious": recent_suspicious,
        "system_modes": {
            "database": get_db_mode(),
            "cache": cache.backend_mode,
            "knowledge_graph": get_graph_store().backend_mode,
            "rag_engine": get_rag_engine().backend_mode,
            "llm_mode": f"gemini ({settings.GEMINI_MODEL})" if settings.has_gemini_key else "deterministic_fallback",
            "data_label": "synthetic_demo_dataset",
        },
    }
    cache.set_json("dashboard_summary_v1", summary, ttl_seconds=8)
    return summary


@router.get("/audit-logs")
def get_audit_logs(limit: int = Query(50, ge=1, le=200), db: Session = Depends(get_db)) -> Dict[str, Any]:
    rows = db.query(AuditLog).order_by(AuditLog.created_at.desc()).limit(limit).all()
    return {
        "items": [
            {
                "id": r.id,
                "actor": r.actor,
                "action": r.action,
                "entity_type": r.entity_type,
                "entity_id": r.entity_id,
                "details": r.details_json,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ]
    }


# ---- WebSocket Live Stream ----

@router.websocket("/ws/live")
async def websocket_live(ws: WebSocket) -> None:
    await ws_manager.connect(ws)
    try:
        await ws.send_json(
            {
                "event": "connected",
                "data": {
                    "message": "Connected to PayGuard AI live telemetry stream.",
                    "clients": ws_manager.client_count,
                },
            }
        )
        while True:
            msg = await ws.receive_text()
            if msg.strip().lower() == "ping":
                await ws.send_json({"event": "pong", "data": {}})
    except WebSocketDisconnect:
        await ws_manager.disconnect(ws)
    except Exception:
        await ws_manager.disconnect(ws)
