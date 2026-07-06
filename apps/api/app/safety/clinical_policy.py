from __future__ import annotations

import re
from typing import Any

from apps.api.app.schemas.common import WarningMessage

DISALLOWED_CLINICAL_TERMS = {
    r"\bdiagnosis\b": "clinical assessment",
    r"\bdiagnostic\b": "clinical",
    r"\bdiagnosed\b": "identified for review",
    r"\bprescription\b": "care recommendation",
    r"\bprescribe\b": "recommend",
    r"\bcure\b": "improve",
}


def sanitize_clinical_text(text: str) -> str:
    safe_text = text
    for pattern, replacement in DISALLOWED_CLINICAL_TERMS.items():
        safe_text = re.sub(pattern, replacement, safe_text, flags=re.IGNORECASE)
    return safe_text


def build_clinical_red_flags(
    profile: dict[str, int],
    low_confidence: bool,
    quality_score: float,
    symptoms: dict[str, Any] | None = None,
) -> list[WarningMessage]:
    symptoms = symptoms or {}
    warnings: list[WarningMessage] = []
    if quality_score < 0.45:
        warnings.append(
            WarningMessage(
                code="low_image_quality",
                severity="warning",
                message="Image quality limits confidence in the current clinician-assist assessment.",
            )
        )
    if low_confidence:
        warnings.append(
            WarningMessage(
                code="low_confidence",
                severity="warning",
                message="Model confidence is reduced. Additional views or repeat capture would improve clinician review quality.",
            )
        )
    if profile.get("interfollicular_erythema", 0) >= 3:
        warnings.append(
            WarningMessage(
                code="priority_erythema_review",
                severity="warning",
                message="Marked redness is present and merits clinician review.",
            )
        )
    if profile.get("follicular_pustules", 0) >= 2:
        warnings.append(
            WarningMessage(
                code="priority_pustule_review",
                severity="warning",
                message="Inflammatory follicular changes are present and merit clinician review.",
            )
        )
    if profile.get("hair_loss", 0) >= 3:
        warnings.append(
            WarningMessage(
                code="priority_hair_loss_review",
                severity="warning",
                message="Advanced visible hair-loss burden is present and merits clinician review.",
            )
        )
    if symptoms.get("pain") or symptoms.get("recent_chemical_services"):
        warnings.append(
            WarningMessage(
                code="symptom_context_review",
                severity="info",
                message="Submitted symptom context should be reviewed alongside image findings.",
            )
        )
    return warnings


def determine_review_level(red_flags: list[WarningMessage], quality_score: float) -> tuple[str, bool]:
    high_priority_codes = {"priority_erythema_review", "priority_pustule_review", "priority_hair_loss_review"}
    if any(item.code in high_priority_codes for item in red_flags):
        return "priority_review", True
    if quality_score < 0.45 or red_flags:
        return "clinician_review", True
    return "routine_followup", False
