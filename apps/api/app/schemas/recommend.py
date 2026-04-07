from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from apps.api.app.schemas.analyze import AnalysisResponse, ScalpProfile
from apps.api.app.schemas.common import ProductRecommendation, WarningMessage


class RecommendationRequest(BaseModel):
    profile: ScalpProfile
    questionnaire: dict[str, Any] | None = None
    top_k: int = Field(default=5, ge=1, le=10)
    max_price: float | None = Field(default=None, gt=0)


class RecommendationResponse(BaseModel):
    version: str = "v1"
    catalog_version: str
    recommendations: list[ProductRecommendation]
    routine_guidance: list[str]
    warnings: list[WarningMessage]


class AnalyzeAndRecommendResponse(BaseModel):
    analysis: AnalysisResponse
    recommendation: RecommendationResponse
