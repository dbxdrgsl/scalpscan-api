from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from apps.api.app.config import get_settings
from apps.api.app.safety.policy import build_summary, build_warnings
from apps.api.app.schemas.analyze import AnalysisResponse, ConfidenceProfile, PerViewAnalysis, ScalpProfile
from ml.data.manifest.constants import TARGET_NAMES, VIEW_CODES
from ml.inference.predictor import PredictionResult, ScalpPredictor

LOCALIZED_TARGETS = {
    "interfollicular_erythema",
    "follicular_pustules",
    "hair_loss",
}


@dataclass(frozen=True)
class ImageInput:
    image_bytes: bytes
    file_name: str
    capture_view: str | None = None


@dataclass(frozen=True)
class ViewPrediction:
    image_index: int
    file_name: str
    capture_view: str | None
    view_name: str | None
    prediction: PredictionResult
    fusion_weight: float
    usable_for_fusion: bool


def _contextual_summary(profile: dict[str, int], image_count: int) -> str:
    summary = build_summary(profile)
    if image_count <= 1:
        return summary
    return summary.replace("current image", "current image set").replace("this image", "this image set")


class AnalysisService:
    def __init__(self) -> None:
        settings = get_settings()
        self.predictor = ScalpPredictor(
            artifact_dir=settings.model_dir,
            low_confidence_threshold=settings.low_confidence_threshold,
        )
        self.low_confidence_threshold = settings.low_confidence_threshold

    def model_info(self) -> dict[str, object]:
        return {
            "available": self.predictor.available,
            "artifact_dir": str(self.predictor.artifact_dir),
            "config": self.predictor.config,
            "metrics": self.predictor.metrics,
        }

    def analyze_image(
        self,
        image_bytes: bytes,
        file_name: str = "image_0.jpg",
        capture_view: str | None = None,
    ) -> AnalysisResponse:
        return self.analyze_images(
            [ImageInput(image_bytes=image_bytes, file_name=file_name, capture_view=capture_view)],
        )

    def analyze_images(self, images: list[ImageInput]) -> AnalysisResponse:
        if not images:
            raise ValueError("At least one image is required.")

        view_predictions = [self._predict_view(index=index, payload=payload) for index, payload in enumerate(images)]
        fusion_candidates = [view for view in view_predictions if view.usable_for_fusion] or view_predictions

        aggregate_profile = self._fuse_profile(fusion_candidates)
        aggregate_confidence = self._fuse_confidence(fusion_candidates)
        aggregate_low_confidence = min(aggregate_confidence.values()) < self.low_confidence_threshold
        capture_views = [view.capture_view for view in view_predictions if view.capture_view]
        analytics = self._build_analytics(
            profile=aggregate_profile,
            confidence=aggregate_confidence,
            low_confidence=aggregate_low_confidence,
            image_count=len(view_predictions),
            fused_image_count=len(fusion_candidates),
            low_confidence_image_count=sum(1 for view in view_predictions if view.prediction.low_confidence),
            capture_views=capture_views,
            mode="multi_image" if len(view_predictions) > 1 else "single_image",
            fusion_method="confidence_aware_multi_view_v1" if len(view_predictions) > 1 else "single_image",
        )

        return AnalysisResponse(
            model_version="artifact" if self.predictor.available else "unavailable",
            profile=ScalpProfile(**aggregate_profile),
            confidence=ConfidenceProfile(**aggregate_confidence),
            analytics=analytics,
            summary=_contextual_summary(aggregate_profile, len(view_predictions)),
            warnings=build_warnings(aggregate_profile, low_confidence=aggregate_low_confidence),
            low_confidence=aggregate_low_confidence,
            per_view=[self._to_per_view_analysis(view) for view in view_predictions],
        )

    def _predict_view(self, index: int, payload: ImageInput) -> ViewPrediction:
        normalized_view = self._normalize_capture_view(payload.capture_view)
        prediction = self.predictor.predict(payload.image_bytes)
        fusion_weight = self._mean(prediction.confidence.values())
        return ViewPrediction(
            image_index=index,
            file_name=payload.file_name,
            capture_view=normalized_view,
            view_name=VIEW_CODES.get(normalized_view) if normalized_view else None,
            prediction=prediction,
            fusion_weight=fusion_weight,
            usable_for_fusion=not prediction.low_confidence,
        )

    def _to_per_view_analysis(self, view: ViewPrediction) -> PerViewAnalysis:
        analytics = self._build_analytics(
            profile=view.prediction.profile,
            confidence=view.prediction.confidence,
            low_confidence=view.prediction.low_confidence,
            image_count=1,
            fused_image_count=1 if view.usable_for_fusion else 0,
            low_confidence_image_count=1 if view.prediction.low_confidence else 0,
            capture_views=[view.capture_view] if view.capture_view else [],
            mode="single_image",
            fusion_method="single_view",
        )
        return PerViewAnalysis(
            image_index=view.image_index,
            file_name=view.file_name,
            capture_view=view.capture_view,
            view_name=view.view_name,
            profile=ScalpProfile(**view.prediction.profile),
            confidence=ConfidenceProfile(**view.prediction.confidence),
            analytics=analytics,
            summary=_contextual_summary(view.prediction.profile, 1),
            warnings=build_warnings(view.prediction.profile, low_confidence=view.prediction.low_confidence),
            low_confidence=view.prediction.low_confidence,
            usable_for_fusion=view.usable_for_fusion,
            fusion_weight=view.fusion_weight,
        )

    def _fuse_profile(self, views: list[ViewPrediction]) -> dict[str, int]:
        fused: dict[str, int] = {}
        for target_name in TARGET_NAMES:
            scores = [view.prediction.profile[target_name] for view in views]
            confidences = [view.prediction.confidence[target_name] for view in views]
            weighted_mean = self._weighted_mean(scores, confidences)
            fused_score = int(round(weighted_mean))
            max_score = max(scores)
            max_score_confidence = max(
                confidence for score, confidence in zip(scores, confidences, strict=True) if score == max_score
            )
            if target_name in LOCALIZED_TARGETS and max_score_confidence >= self.low_confidence_threshold:
                fused_score = max(fused_score, max_score)
            fused[target_name] = max(0, min(3, fused_score))
        return fused

    def _fuse_confidence(self, views: list[ViewPrediction]) -> dict[str, float]:
        fused: dict[str, float] = {}
        for target_name in TARGET_NAMES:
            confidences = [view.prediction.confidence[target_name] for view in views]
            scores = [view.prediction.profile[target_name] for view in views]
            max_score = max(scores)
            max_score_confidence = max(
                confidence for score, confidence in zip(scores, confidences, strict=True) if score == max_score
            )
            weighted_confidence = self._weighted_confidence(confidences)
            fused[target_name] = max(weighted_confidence, max_score_confidence) if target_name in LOCALIZED_TARGETS else weighted_confidence
        return fused

    def _build_analytics(
        self,
        profile: dict[str, int],
        confidence: dict[str, float],
        low_confidence: bool,
        image_count: int,
        fused_image_count: int,
        low_confidence_image_count: int,
        capture_views: list[str],
        mode: str,
        fusion_method: str,
    ) -> dict[str, object]:
        return {
            "dominant_concern": max(profile, key=profile.get),
            "highest_severity": max(profile.values()),
            "oiliness_score": profile["excess_sebum"],
            "inflammation_score": max(profile["interfollicular_erythema"], profile["follicular_pustules"]),
            "flaking_score": max(profile["micro_flaking"], profile["dandruff"]),
            "hair_loss_score": profile["hair_loss"],
            "low_confidence": low_confidence,
            "analysis_mode": mode,
            "image_count": image_count,
            "fused_image_count": fused_image_count,
            "low_confidence_image_count": low_confidence_image_count,
            "capture_views": capture_views,
            "capture_view_names": [VIEW_CODES.get(code, "unknown") for code in capture_views],
            "coverage_complete": all(code in capture_views for code in VIEW_CODES),
            "fusion_method": fusion_method,
            "mean_confidence": round(self._mean(confidence.values()), 4),
        }

    @staticmethod
    def _normalize_capture_view(capture_view: str | None) -> str | None:
        if capture_view is None:
            return None
        normalized = capture_view.strip().upper()
        return normalized or None

    @staticmethod
    def _mean(values: object) -> float:
        numbers = list(values)
        if not numbers:
            return 0.0
        return float(sum(numbers) / len(numbers))

    @staticmethod
    def _weighted_mean(scores: list[int], confidences: list[float]) -> float:
        total_confidence = sum(confidences)
        if total_confidence <= 0:
            return float(sum(scores) / len(scores))
        return float(sum(score * confidence for score, confidence in zip(scores, confidences, strict=True)) / total_confidence)

    @staticmethod
    def _weighted_confidence(confidences: list[float]) -> float:
        total_confidence = sum(confidences)
        if total_confidence <= 0:
            return 0.0
        return float(sum(confidence * confidence for confidence in confidences) / total_confidence)


@lru_cache(maxsize=1)
def get_analysis_service() -> AnalysisService:
    return AnalysisService()
