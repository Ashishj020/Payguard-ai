from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    email: Mapped[str] = mapped_column(String(120), unique=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False, default="analyst")
    password_hash: Mapped[str] = mapped_column(String(256), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    version: Mapped[str] = mapped_column(String(32), nullable=False)
    framework: Mapped[str] = mapped_column(String(32), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    precision: Mapped[float] = mapped_column(Float, nullable=False)
    recall: Mapped[float] = mapped_column(Float, nullable=False)
    f1_score: Mapped[float] = mapped_column(Float, nullable=False)
    roc_auc: Mapped[float] = mapped_column(Float, nullable=False)
    pr_auc: Mapped[float] = mapped_column(Float, nullable=False)
    optimal_threshold: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)
    inference_latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class Transaction(Base):
    __tablename__ = "transactions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    customer_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    card_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    card_network: Mapped[str] = mapped_column(String(32), nullable=False, default="Visa")
    merchant_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    merchant_name: Mapped[str] = mapped_column(String(128), nullable=False)
    merchant_category: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    device_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    ip_address: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    amount: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    hour: Mapped[int] = mapped_column(Integer, nullable=False)
    day_of_week: Mapped[int] = mapped_column(Integer, nullable=False)
    is_online: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    tx_frequency_24h: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    time_since_prev_tx_min: Mapped[float | None] = mapped_column(Float, nullable=True)
    geo_distance_km: Mapped[float | None] = mapped_column(Float, nullable=True)
    device_consistency: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    customer_avg_amount: Mapped[float] = mapped_column(Float, nullable=False, default=90.0)
    customer_std_amount: Mapped[float] = mapped_column(Float, nullable=False, default=45.0)
    ip_account_count_prior: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    device_account_count_prior: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    ground_truth_fraud: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fraud_scenario: Mapped[str | None] = mapped_column(String(64), nullable=True)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    predictions: Mapped[list["Prediction"]] = relationship(
        "Prediction", back_populates="transaction", cascade="all, delete-orphan"
    )
    investigations: Mapped[list["Investigation"]] = relationship(
        "Investigation", back_populates="transaction", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_tx_cust_ts", "customer_id", "timestamp"),
        Index("ix_tx_cat_amt", "merchant_category", "amount"),
    )


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("transactions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(32), nullable=False)
    fraud_probability: Mapped[float] = mapped_column(Float, nullable=False)
    risk_score: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    risk_category: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    predicted_fraud: Mapped[bool] = mapped_column(Boolean, nullable=False, index=True)
    threshold_used: Mapped[float] = mapped_column(Float, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    top_features_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    shap_explanation_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)

    transaction: Mapped["Transaction"] = relationship("Transaction", back_populates="predictions")


class Investigation(Base):
    __tablename__ = "investigations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    transaction_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("transactions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="completed", index=True)
    llm_mode: Mapped[str] = mapped_column(String(64), nullable=False, default="deterministic_fallback")
    final_risk_level: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    final_risk_score: Mapped[int] = mapped_column(Integer, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)
    human_review_required: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    human_review_decision: Mapped[str | None] = mapped_column(String(64), nullable=True)
    human_reviewer: Mapped[str | None] = mapped_column(String(64), nullable=True)
    human_review_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    final_report_md: Mapped[str] = mapped_column(Text, nullable=False, default="")
    summary_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    trace_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    created_by: Mapped[str] = mapped_column(String(64), nullable=False, default="demo_analyst")
    total_duration_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    transaction: Mapped["Transaction"] = relationship("Transaction", back_populates="investigations")
    findings: Mapped[list["InvestigationFinding"]] = relationship(
        "InvestigationFinding", back_populates="investigation", cascade="all, delete-orphan"
    )


class InvestigationFinding(Base):
    __tablename__ = "investigation_findings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    investigation_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("investigations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    agent_name: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    finding_type: Mapped[str] = mapped_column(String(64), nullable=False)
    severity: Mapped[str] = mapped_column(String(32), nullable=False, default="info")
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    investigation: Mapped["Investigation"] = relationship("Investigation", back_populates="findings")


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    actor: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    action: Mapped[str] = mapped_column(String(96), nullable=False, index=True)
    entity_type: Mapped[str] = mapped_column(String(64), nullable=False)
    entity_id: Mapped[str | None] = mapped_column(String(96), nullable=True)
    details_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
