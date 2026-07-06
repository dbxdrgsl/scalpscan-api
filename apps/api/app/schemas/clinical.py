from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from apps.api.app.schemas.analyze import ConfidenceProfile, ScalpProfile
from apps.api.app.schemas.common import WarningMessage


class ClinicalImageQuality(BaseModel):
    image_index: int = Field(ge=0)
    file_name: str
    modality: str
    capture_view: str | None = None
    score: float = Field(ge=0.0, le=1.0)
    brightness: float = Field(ge=0.0, le=1.0)
    contrast: float = Field(ge=0.0, le=1.0)
    sharpness: float = Field(ge=0.0, le=1.0)
    low_quality: bool


class ClinicalQualitySummary(BaseModel):
    overall_score: float = Field(ge=0.0, le=1.0)
    low_quality: bool
    summary: str
    per_image: list[ClinicalImageQuality]


class ClinicalEvidenceReference(BaseModel):
    id: str
    finding_code: str
    image_index: int = Field(ge=0)
    file_name: str
    modality: str
    capture_view: str | None = None
    rationale: str


class ClinicalFinding(BaseModel):
    code: str
    title: str
    summary: str
    severity: Literal["low", "moderate", "high"]
    evidence_ids: list[str] = Field(default_factory=list)


class ClinicalReviewRecommendation(BaseModel):
    level: Literal["routine_followup", "clinician_review", "priority_review"]
    review_required: bool
    summary: str


class ClinicalTrace(BaseModel):
    model_version: str
    ontology_version: str
    dataset_versions: dict[str, str]
    modalities_used: list[str]
    missing_modalities: list[str]
    artifact_mode: str


class ClinicalAnalysisResponse(BaseModel):
    version: str = "v2"
    scalp_profile: ScalpProfile
    confidence: ConfidenceProfile
    quality: ClinicalQualitySummary
    red_flags: list[WarningMessage]
    clinical_findings: list[ClinicalFinding]
    review_recommendation: ClinicalReviewRecommendation
    evidence: list[ClinicalEvidenceReference]
    trace: ClinicalTrace
