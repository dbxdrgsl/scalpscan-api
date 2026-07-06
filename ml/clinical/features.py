from __future__ import annotations

from datetime import datetime
from typing import Any

from ml.data.manifest.constants import TARGET_NAMES

STRUCTURED_FEATURE_NAMES = [
    "age_teens_or_unknown",
    "age_20s",
    "age_30s",
    "age_40s",
    "age_50_plus",
    "sex_female",
    "sex_male",
    "known_condition_count",
    "current_product_count",
    "treatment_count",
    "history_field_density",
    "sensitive_history",
    "itch_score",
    "pain_score",
    "shedding_increase",
    "recent_chemical_services",
]

LONGITUDINAL_FEATURE_NAMES = [
    "prior_scan_count",
    "days_since_last_scan",
    "recent_treatment_changes",
    "prior_mean_micro_flaking",
    "prior_mean_excess_sebum",
    "prior_mean_interfollicular_erythema",
    "prior_mean_follicular_pustules",
    "prior_mean_dandruff",
    "prior_mean_hair_loss",
]


def _normalize_text(value: Any) -> str:
    return str(value or "").strip().lower()


def _bucket_age(age_value: Any) -> int:
    age_text = _normalize_text(age_value)
    if "20" in age_text or "20대" in age_text:
        return 1
    if "30" in age_text or "30대" in age_text:
        return 2
    if "40" in age_text or "40대" in age_text:
        return 3
    if any(token in age_text for token in ("50", "60", "50대", "60대")):
        return 4
    return 0


def _normalize_sex(value: Any) -> str:
    text = _normalize_text(value)
    if text in {"female", "f", "woman", "여"}:
        return "female"
    if text in {"male", "m", "man", "남"}:
        return "male"
    return ""


def _normalized_count(value: Any, cap: float = 4.0) -> float:
    if isinstance(value, list):
        count = len(value)
    elif isinstance(value, dict):
        count = len(value)
    elif value:
        count = 1
    else:
        count = 0
    return min(1.0, float(count) / cap)


def _normalized_scalar(value: Any) -> float:
    if isinstance(value, (int, float)):
        numeric = float(value)
    else:
        text = _normalize_text(value)
        if not text:
            return 0.0
        if text in {"none", "no", "없음", "없다", "하지않음"}:
            return 0.0
        if text in {"mild", "low", "slight", "경증"}:
            return 0.33
        if text in {"moderate", "medium", "중등도"}:
            return 0.66
        if text in {"severe", "high", "중증"}:
            return 1.0
        try:
            numeric = float(text)
        except ValueError:
            return 1.0
    return max(0.0, min(1.0, numeric / 10.0 if numeric > 1.0 else numeric))


def encode_structured_features(
    patient_context: dict[str, Any] | None = None,
    symptoms: dict[str, Any] | None = None,
) -> list[float]:
    patient_context = patient_context or {}
    symptoms = symptoms or {}
    vector = [0.0] * len(STRUCTURED_FEATURE_NAMES)

    age_bucket = _bucket_age(patient_context.get("age_band") or patient_context.get("age"))
    vector[age_bucket] = 1.0

    sex = _normalize_sex(patient_context.get("sex_at_birth") or patient_context.get("gender"))
    if sex == "female":
        vector[5] = 1.0
    elif sex == "male":
        vector[6] = 1.0

    vector[7] = _normalized_count(patient_context.get("known_conditions"))
    vector[8] = _normalized_count(patient_context.get("current_products"))
    vector[9] = _normalized_count(patient_context.get("treatments"))
    vector[10] = min(1.0, float(len(patient_context)) / 12.0)

    combined_history = " ".join(
        _normalize_text(value)
        for value in (
            patient_context.get("history"),
            patient_context.get("hair_history"),
            patient_context.get("scalp_history"),
            patient_context.get("known_conditions"),
        )
    )
    vector[11] = 1.0 if any(token in combined_history for token in ("sensitive", "irrit", "민감")) else 0.0
    vector[12] = _normalized_scalar(symptoms.get("itch"))
    vector[13] = _normalized_scalar(symptoms.get("pain"))
    vector[14] = 1.0 if "increase" in _normalize_text(symptoms.get("shedding_change")) or _normalize_text(symptoms.get("shedding_change")) in {"yes", "예"} else 0.0
    vector[15] = 1.0 if symptoms.get("recent_chemical_services") else 0.0
    return vector


def encode_longitudinal_features(longitudinal: dict[str, Any] | None = None) -> list[float]:
    longitudinal = longitudinal or {}
    vector = [0.0] * len(LONGITUDINAL_FEATURE_NAMES)
    prior_scores = longitudinal.get("prior_scores") if isinstance(longitudinal.get("prior_scores"), list) else []
    vector[0] = min(1.0, len(prior_scores) / 12.0)

    last_scan = longitudinal.get("last_scan_at")
    if last_scan:
        try:
            days = abs((datetime.now(datetime.utcnow().astimezone().tzinfo) - datetime.fromisoformat(str(last_scan))).days)
        except ValueError:
            days = 0
        vector[1] = min(1.0, days / 180.0)

    vector[2] = _normalized_count(longitudinal.get("recent_treatment_changes"))
    for offset, target_name in enumerate(TARGET_NAMES, start=3):
        values = [
            float(item.get(target_name, 0))
            for item in prior_scores
            if isinstance(item, dict) and item.get(target_name) is not None
        ]
        vector[offset] = min(1.0, (sum(values) / len(values) / 3.0) if values else 0.0)
    return vector
