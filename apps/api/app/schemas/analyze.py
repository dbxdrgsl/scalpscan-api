from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from apps.api.app.schemas.common import WarningMessage


class ScalpProfile(BaseModel):
    micro_flaking: int = Field(ge=0, le=3)
    excess_sebum: int = Field(ge=0, le=3)
    interfollicular_erythema: int = Field(ge=0, le=3)
    follicular_pustules: int = Field(ge=0, le=3)
    dandruff: int = Field(ge=0, le=3)
    hair_loss: int = Field(ge=0, le=3)


class ConfidenceProfile(BaseModel):
    micro_flaking: float = Field(ge=0.0, le=1.0)
    excess_sebum: float = Field(ge=0.0, le=1.0)
    interfollicular_erythema: float = Field(ge=0.0, le=1.0)
    follicular_pustules: float = Field(ge=0.0, le=1.0)
    dandruff: float = Field(ge=0.0, le=1.0)
    hair_loss: float = Field(ge=0.0, le=1.0)


class PerViewAnalysis(BaseModel):
    image_index: int = Field(ge=0)
    file_name: str
    capture_view: str | None = None
    view_name: str | None = None
    profile: ScalpProfile
    confidence: ConfidenceProfile
    analytics: dict[str, Any]
    summary: str
    warnings: list[WarningMessage]
    low_confidence: bool
    usable_for_fusion: bool
    fusion_weight: float = Field(ge=0.0)


class AnalysisResponse(BaseModel):
    version: str = "v1"
    model_version: str
    profile: ScalpProfile
    confidence: ConfidenceProfile
    analytics: dict[str, Any]
    summary: str
    warnings: list[WarningMessage]
    low_confidence: bool
    per_view: list[PerViewAnalysis] = Field(default_factory=list)
