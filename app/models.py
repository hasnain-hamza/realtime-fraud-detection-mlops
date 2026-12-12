"""Pydantic schemas with strict validation."""
from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from .data import CURRENCIES, MERCHANT_CATEGORIES


class TransactionIn(BaseModel):
    amount: float = Field(..., gt=0, le=10_000_000, description="Transaction amount, must be positive")
    currency: str = Field(default="PKR")
    merchant_category: str
    country: str = Field(..., min_length=2, max_length=2)
    home_country: str = Field(..., min_length=2, max_length=2)
    device: str
    hour: int = Field(..., ge=0, le=23)
    velocity_1h: int = Field(..., ge=0, le=1000)
    velocity_24h: int = Field(..., ge=0, le=10000)
    avg_amount_30d: float = Field(..., gt=0, le=10_000_000)
    transaction_id: str | None = None

    @field_validator("currency")
    @classmethod
    def check_currency(cls, v: str) -> str:
        if v.upper() not in CURRENCIES:
            raise ValueError(f"currency must be one of {CURRENCIES}")
        return v.upper()

    @field_validator("merchant_category")
    @classmethod
    def check_merchant(cls, v: str) -> str:
        if v not in MERCHANT_CATEGORIES:
            raise ValueError(f"merchant_category must be one of {MERCHANT_CATEGORIES}")
        return v

    @field_validator("device")
    @classmethod
    def check_device(cls, v: str) -> str:
        if v not in ("mobile", "desktop", "pos"):
            raise ValueError("device must be mobile, desktop or pos")
        return v

    @field_validator("country", "home_country")
    @classmethod
    def check_country(cls, v: str) -> str:
        return v.upper()

class BatchIn(BaseModel):
    transactions: list[TransactionIn] = Field(..., min_length=1, max_length=100)

class FeedbackIn(BaseModel):
    scored_id: int = Field(..., gt=0)
    is_fraud: bool

class PredictionOut(BaseModel):
    scored_id: int | None = None
    fraud_probability: float
    label: str
    risk_band: str
    top_features: list[dict]
    latency_ms: float
