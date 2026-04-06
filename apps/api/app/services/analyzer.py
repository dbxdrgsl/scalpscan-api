from __future__ import annotations

from functools import lru_cache

from apps.api.app.config import get_settings
from apps.api.app.safety.policy import build_summary, build_warnings
from apps.api.app.schemas.analyze import AnalysisResponse, ConfidenceProfile, ScalpProfile
from ml.inference.predictor import ModelNotReadyError, ScalpPredictor


class AnalysisService:
    def __init__(self) -> None:
        settings = get_settings()
        self.predictor = ScalpPredictor(
            artifact_dir=settings.model_dir,
            low_confidence_threshold=settings.low_confidence_threshold,
        )

    def model_info(self) -> dict[str, object]:
        return {
            "available": self.predictor.available,
            "artifact_dir": str(self.predictor.artifact_dir),
            "config": self.predictor.config,
            "metrics": self.predictor.metrics,
        }

    def analyze_image(self, image_bytes: bytes) -> AnalysisResponse:
        prediction = self.predictor.predict(image_bytes)
        warnings = build_warnings(prediction.profile, low_confidence=prediction.low_confidence)
        analytics = {
            "dominant_concern": max(prediction.profile, key=prediction.profile.get),
            "highest_severity": max(prediction.profile.values()),
            "oiliness_score": prediction.profile["excess_sebum"],
            "inflammation_score": max(prediction.profile["interfollicular_erythema"], prediction.profile["follicular_pustules"]),
            "flaking_score": max(prediction.profile["micro_flaking"], prediction.profile["dandruff"]),
            "hair_loss_score": prediction.profile["hair_loss"],
            "low_confidence": prediction.low_confidence,
        }
        return AnalysisResponse(
            model_version="artifact" if self.predictor.available else "unavailable",
            profile=ScalpProfile(**prediction.profile),
            confidence=ConfidenceProfile(**prediction.confidence),
            analytics=analytics,
            summary=build_summary(prediction.profile),
            warnings=warnings,
            low_confidence=prediction.low_confidence,
        )


@lru_cache(maxsize=1)
def get_analysis_service() -> AnalysisService:
    return AnalysisService()
