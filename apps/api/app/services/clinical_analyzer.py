from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from apps.api.app.config import get_settings
from apps.api.app.safety.clinical_policy import build_clinical_red_flags, determine_review_level, sanitize_clinical_text
from apps.api.app.schemas.analyze import ConfidenceProfile, ScalpProfile
from apps.api.app.schemas.clinical import (
    ClinicalAnalysisResponse,
    ClinicalEvidenceReference,
    ClinicalFinding,
    ClinicalImageQuality,
    ClinicalQualitySummary,
    ClinicalReviewRecommendation,
    ClinicalTrace,
)
from ml.clinical.inference.predictor import ClinicalImagePayload, ClinicalPredictionResult, ClinicalPredictor

TARGET_TITLES = {
    "micro_flaking": "Micro-flaking",
    "excess_sebum": "Excess sebum",
    "interfollicular_erythema": "Interfollicular erythema",
    "follicular_pustules": "Follicular pustules",
    "dandruff": "Dandruff",
    "hair_loss": "Hair loss",
}


@dataclass(frozen=True)
class ClinicalImageInput:
    image_bytes: bytes
    file_name: str
    descriptor: dict[str, Any]


class ClinicalAnalysisService:
    def __init__(self) -> None:
        settings = get_settings()
        self.predictor = ClinicalPredictor(
            artifact_dir=settings.clinical_model_dir,
            consumer_artifact_dir=settings.consumer_model_dir,
            low_confidence_threshold=settings.low_confidence_threshold,
        )
        self.low_confidence_threshold = settings.low_confidence_threshold

    def model_info(self) -> dict[str, object]:
        return {
            "available": self.predictor.available,
            "artifact_dir": str(self.predictor.artifact_dir),
            "artifact_mode": self.predictor.artifact_mode,
            "config": self.predictor.config,
            "metrics": self.predictor.metrics,
            "calibration": self.predictor.calibration,
        }

    def analyze_images(
        self,
        images: list[ClinicalImageInput],
        patient_context: dict[str, Any] | None = None,
        symptoms: dict[str, Any] | None = None,
        longitudinal: dict[str, Any] | None = None,
    ) -> ClinicalAnalysisResponse:
        if not images:
            raise ValueError("At least one image is required.")

        payloads = [
            ClinicalImagePayload(image_bytes=item.image_bytes, descriptor=item.descriptor, file_name=item.file_name)
            for item in images
        ]
        prediction = self.predictor.predict(
            payloads,
            patient_context=patient_context,
            symptoms=symptoms,
            longitudinal=longitudinal,
        )
        red_flags = build_clinical_red_flags(
            prediction.profile,
            prediction.low_confidence,
            prediction.quality_score,
            symptoms=symptoms,
        )
        evidence, findings = self._build_findings_and_evidence(images, prediction)
        review_level, review_required = determine_review_level(red_flags, prediction.quality_score)
        modalities_used = sorted({str(item.descriptor.get("modality", "macro")) for item in images})
        if patient_context or symptoms:
            modalities_used.append("metadata")
        if longitudinal:
            modalities_used.append("longitudinal")
        modalities_used = sorted(set(modalities_used))
        missing_modalities = [
            modality
            for modality in ("macro", "trichoscopy", "metadata", "longitudinal")
            if modality not in modalities_used
        ]

        quality_summary = ClinicalQualitySummary(
            overall_score=prediction.quality_score,
            low_quality=prediction.quality_score < 0.45,
            summary=self._quality_summary(prediction.quality_score),
            per_image=[
                ClinicalImageQuality(
                    image_index=index,
                    file_name=item.file_name,
                    modality=str(item.descriptor.get("modality", "macro")),
                    capture_view=item.descriptor.get("capture_view"),
                    score=assessment.score,
                    brightness=assessment.brightness,
                    contrast=assessment.contrast,
                    sharpness=assessment.sharpness,
                    low_quality=assessment.low_quality,
                )
                for index, (item, assessment) in enumerate(zip(images, prediction.quality_breakdown, strict=True))
            ],
        )

        return ClinicalAnalysisResponse(
            scalp_profile=ScalpProfile(**prediction.profile),
            confidence=ConfidenceProfile(**prediction.confidence),
            quality=quality_summary,
            red_flags=red_flags,
            clinical_findings=findings,
            review_recommendation=ClinicalReviewRecommendation(
                level=review_level,
                review_required=review_required or prediction.review_required,
                summary=self._review_summary(review_level, prediction.low_confidence, prediction.quality_score),
            ),
            evidence=evidence,
            trace=ClinicalTrace(
                model_version=prediction.model_version,
                ontology_version="core_scalp6_v1",
                dataset_versions=self.predictor.config.get("dataset_versions", {"scalp_ko_v1": "v1"}),
                modalities_used=modalities_used,
                missing_modalities=missing_modalities,
                artifact_mode=prediction.artifact_mode,
            ),
        )

    def _build_findings_and_evidence(
        self,
        images: list[ClinicalImageInput],
        prediction: ClinicalPredictionResult,
    ) -> tuple[list[ClinicalEvidenceReference], list[ClinicalFinding]]:
        evidence: list[ClinicalEvidenceReference] = []
        findings: list[ClinicalFinding] = []

        for target_name, score in prediction.profile.items():
            if score <= 0:
                continue
            severity = "low" if score <= 1 else "moderate" if score == 2 else "high"
            finding_code = f"{target_name}_signal"
            evidence_ids: list[str] = []
            candidate_indexes = [
                index
                for index, per_image in enumerate(prediction.per_image_profiles)
                if per_image.get(target_name, 0) > 0
            ] or list(range(len(images)))

            for image_index in candidate_indexes[:2]:
                descriptor = images[image_index].descriptor
                evidence_id = f"{finding_code}:{image_index}"
                evidence_ids.append(evidence_id)
                evidence.append(
                    ClinicalEvidenceReference(
                        id=evidence_id,
                        finding_code=finding_code,
                        image_index=image_index,
                        file_name=images[image_index].file_name,
                        modality=str(descriptor.get("modality", "macro")),
                        capture_view=descriptor.get("capture_view"),
                        rationale=sanitize_clinical_text(
                            f"Visible signal support is strongest in image {image_index + 1} for {TARGET_TITLES[target_name].lower()}."
                        ),
                    )
                )

            findings.append(
                ClinicalFinding(
                    code=finding_code,
                    title=TARGET_TITLES[target_name],
                    severity=severity,
                    evidence_ids=evidence_ids,
                    summary=sanitize_clinical_text(
                        f"Visible features are most consistent with a {severity} {TARGET_TITLES[target_name].lower()} burden in the submitted scalp images."
                    ),
                )
            )
        if not findings:
            findings.append(
                ClinicalFinding(
                    code="no_dominant_concern",
                    title="No dominant visible concern",
                    severity="low",
                    evidence_ids=[],
                    summary="No dominant visible concern exceeded the low-severity threshold in the submitted images.",
                )
            )
        return evidence, findings

    @staticmethod
    def _quality_summary(score: float) -> str:
        if score < 0.45:
            return "Overall image quality is below the preferred review threshold and should be improved if possible."
        if score < 0.7:
            return "Overall image quality is usable for clinician-assist review, though additional views would strengthen evidence."
        return "Overall image quality is strong for clinician-assist review."

    @staticmethod
    def _review_summary(level: str, low_confidence: bool, quality_score: float) -> str:
        if level == "priority_review":
            return sanitize_clinical_text(
                "Priority clinician review is recommended because high-severity visual signals are present."
            )
        if level == "clinician_review":
            if quality_score < 0.45 or low_confidence:
                return sanitize_clinical_text(
                    "Clinician review is recommended because the current evidence package is limited by quality or confidence."
                )
            return sanitize_clinical_text(
                "Clinician review is recommended to interpret the visible signals together with the submitted context."
            )
        return sanitize_clinical_text(
            "Routine follow-up is reasonable if symptoms remain stable and no new concerning changes appear."
        )


@lru_cache(maxsize=1)
def get_clinical_analysis_service() -> ClinicalAnalysisService:
    return ClinicalAnalysisService()
