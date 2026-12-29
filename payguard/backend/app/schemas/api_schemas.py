from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64)
    password: str = Field(..., min_length=4, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str
    role: str
    full_name: str


class TransactionInput(BaseModel):
    transaction_id: Optional[str] = Field(None, max_length=64)
    timestamp: Optional[str] = None
    customer_id: str = Field(default="CUST_0001", max_length=64)
    card_id: Optional[str] = Field(None, max_length=64)
    card_network: str = Field(default="Visa", max_length=32)
    merchant_id: str = Field(default="MERCH_001", max_length=64)
    merchant_name: str = Field(default="Apex Electronics #01", max_length=128)
    merchant_category: str = Field(default="electronics", max_length=64)
    device_id: str = Field(default="DEV_NEW_901", max_length=64)
    ip_address: str = Field(default="198.51.100.10", max_length=64)
    amount: float = Field(..., gt=0, le=1_000_000)
    hour: Optional[int] = Field(None, ge=0, le=23)
    day_of_week: Optional[int] = Field(None, ge=0, le=6)
    is_online: int = Field(default=1, ge=0, le=1)
    tx_frequency_24h: int = Field(default=1, ge=0, le=500)
    time_since_prev_tx_min: Optional[float] = Field(default=120.0, ge=0)
    geo_distance_km: Optional[float] = Field(default=15.0, ge=0, le=25000)
    device_consistency: int = Field(default=1, ge=0, le=1)
    customer_avg_amount: float = Field(default=95.0, gt=0)
    customer_std_amount: float = Field(default=45.0, gt=0)
    ip_account_count_prior: int = Field(default=0, ge=0)
    device_account_count_prior: int = Field(default=0, ge=0)
    model_name: Optional[str] = None
    threshold: Optional[float] = Field(None, ge=0.01, le=0.99)
    persist: bool = True


class BatchPredictRequest(BaseModel):
    transactions: List[TransactionInput] = Field(..., min_length=1, max_length=200)
    model_name: Optional[str] = None
    threshold: Optional[float] = Field(None, ge=0.01, le=0.99)
    include_shap: bool = False


class StartInvestigationRequest(BaseModel):
    transaction_id: str = Field(..., min_length=1, max_length=64)
    deep_investigation: bool = True
    model_name: Optional[str] = None


class HumanReviewDecisionRequest(BaseModel):
    decision: str = Field(..., pattern="^(approved_legitimate|escalated_to_l2|requested_step_up|dismissed)$")
    notes: str = Field(default="", max_length=1500)
