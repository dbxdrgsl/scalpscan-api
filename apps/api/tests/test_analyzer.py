from __future__ import annotations

from apps.api.app.services.analyzer import AnalysisService, ImageInput
from ml.inference.predictor import PredictionResult


class FakePredictor:
    def __init__(self, predictions: list[PredictionResult]) -> None:
        self._predictions = predictions
        self.available = True
        self.artifact_dir = "runtime_assets/model"
        self.config = {"image_size": 128}
        self.metrics = {"accuracy": 0.7}

    def predict(self, image_bytes: bytes) -> PredictionResult:
        _ = image_bytes
        return self._predictions.pop(0)


def test_analyze_images_returns_per_view_and_fused_profile():
    service = AnalysisService.__new__(AnalysisService)
    service.low_confidence_threshold = 0.55
    service.predictor = FakePredictor(
        [
            PredictionResult(
                profile={
                    "micro_flaking": 1,
                    "excess_sebum": 2,
                    "interfollicular_erythema": 1,
                    "follicular_pustules": 0,
                    "dandruff": 2,
                    "hair_loss": 0,
                },
                confidence={
                    "micro_flaking": 0.8,
                    "excess_sebum": 0.9,
                    "interfollicular_erythema": 0.7,
                    "follicular_pustules": 0.8,
                    "dandruff": 0.85,
                    "hair_loss": 0.75,
                },
                low_confidence=False,
            ),
            PredictionResult(
                profile={
                    "micro_flaking": 0,
                    "excess_sebum": 1,
                    "interfollicular_erythema": 3,
                    "follicular_pustules": 2,
                    "dandruff": 1,
                    "hair_loss": 2,
                },
                confidence={
                    "micro_flaking": 0.7,
                    "excess_sebum": 0.75,
                    "interfollicular_erythema": 0.92,
                    "follicular_pustules": 0.88,
                    "dandruff": 0.7,
                    "hair_loss": 0.81,
                },
                low_confidence=False,
            ),
        ]
    )

    response = service.analyze_images(
        [
            ImageInput(image_bytes=b"image-1", file_name="top.jpg", capture_view="TH"),
            ImageInput(image_bytes=b"image-2", file_name="back.jpg", capture_view="BH"),
        ]
    )

    assert len(response.per_view) == 2
    assert response.analytics["analysis_mode"] == "multi_image"
    assert response.analytics["image_count"] == 2
    assert response.analytics["capture_views"] == ["TH", "BH"]
    assert response.profile.interfollicular_erythema == 3
    assert response.profile.follicular_pustules == 2
    assert response.profile.hair_loss == 2
    assert response.per_view[0].capture_view == "TH"
    assert response.per_view[1].capture_view == "BH"
