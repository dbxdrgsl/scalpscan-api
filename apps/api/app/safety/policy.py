from __future__ import annotations

from apps.api.app.schemas.common import WarningMessage


def build_warnings(profile: dict[str, int], low_confidence: bool = False) -> list[WarningMessage]:
    warnings: list[WarningMessage] = []
    if low_confidence:
        warnings.append(
            WarningMessage(
                code="low_confidence",
                severity="warning",
                message="The scan had low confidence. Consider retaking the image with steadier framing and clearer lighting.",
            )
        )
    if profile.get("interfollicular_erythema", 0) >= 3:
        warnings.append(
            WarningMessage(
                code="severe_redness",
                severity="warning",
                message="High redness was detected. Consider a dermatologist review, especially if symptoms persist.",
            )
        )
    if profile.get("follicular_pustules", 0) >= 2:
        warnings.append(
            WarningMessage(
                code="pustule_escalation",
                severity="warning",
                message="Pustule-related signs were detected. A dermatologist review is recommended.",
            )
        )
    if profile.get("hair_loss", 0) >= 3:
        warnings.append(
            WarningMessage(
                code="severe_hair_loss",
                severity="warning",
                message="Severe hair-loss concern was detected. Consider a dermatologist or trichology consultation.",
            )
        )
    return warnings


def build_routine_guidance(profile: dict[str, int]) -> list[str]:
    guidance: list[str] = []
    if profile.get("dandruff", 0) >= 2 or profile.get("micro_flaking", 0) >= 2:
        guidance.append("Prioritize scalp-clearing products and avoid over-scratching between washes.")
    if profile.get("excess_sebum", 0) >= 2:
        guidance.append("Prefer oil-control scalp care and lighter leave-in products.")
    if profile.get("interfollicular_erythema", 0) >= 2:
        guidance.append("Prefer gentle, soothing scalp care and avoid aggressive scrubs.")
    if profile.get("hair_loss", 0) >= 2:
        guidance.append("Track scans over time and monitor for rapid change or increased shedding.")
    if not guidance:
        guidance.append("Maintain a gentle scalp-care routine and continue tracking changes over time.")
    return guidance


def build_summary(profile: dict[str, int]) -> str:
    dominant_target, dominant_score = max(profile.items(), key=lambda item: item[1])
    if dominant_score <= 0:
        return "The scan looks generally balanced with no major scalp concerns in the current image."
    label = dominant_target.replace("_", " ")
    return f"The scan is most consistent with {label} being the dominant visible concern in this image."
