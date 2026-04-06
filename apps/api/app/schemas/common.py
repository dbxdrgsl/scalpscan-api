from __future__ import annotations

from pydantic import BaseModel, Field


class WarningMessage(BaseModel):
    code: str
    message: str
    severity: str = Field(default="info")


class ProductRecommendation(BaseModel):
    brand: str
    product_name: str
    full_title: str
    score: float
    reasons: list[str]
    current_price: float | None = None
    currency: str | None = None
    availability: str | None = None
    product_url: str | None = None
    image_url: str | None = None
