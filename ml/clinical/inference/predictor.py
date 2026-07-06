from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from ml.clinical.features import encode_longitudinal_features, encode_structured_features
from ml.clinical.inference.artifact import load_clinical_artifact
from ml.clinical.quality import QualityAssessment, estimate_image_quality
from ml.clinical.training.model import decode_clinical_outputs
from ml.data.manifest.constants import TARGET_NAMES
from ml.inference.predictor import ModelNotReadyError, PredictionResult, ScalpPredictor
from ml.training.dataset import image_to_tensor


@dataclass(frozen=True)
class ClinicalImagePayload:
    image_bytes: bytes
    descriptor: dict[str, Any]
    file_name: str


@dataclass(frozen=True)
class ClinicalPredictionResult:
    profile: dict[str, int]
    confidence: dict[str, float]
    quality_score: float
    quality_breakdown: list[QualityAssessment]
    review_required: bool
    review_score: float
    low_confidence: bool
    artifact_mode: str
    model_version: str
    per_image_profiles: list[dict[str, int]]
    per_image_confidence: list[dict[str, float]]


class ClinicalPredictor:
    def __init__(
        self,
        artifact_dir: Path,
        consumer_artifact_dir: Path | None = None,
        low_confidence_threshold: float = 0.55,
    ) -> None:
        self.artifact_dir = artifact_dir
        self.consumer_artifact_dir = consumer_artifact_dir
        self.low_confidence_threshold = low_confidence_threshold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.config: dict[str, Any] = {}
        self.metrics: dict[str, Any] = {}
        self.calibration: dict[str, Any] = {}
        self.available = False
        self.artifact_mode = "unavailable"
        self.consumer_predictor: ScalpPredictor | None = None
        self.reload()

    def reload(self) -> None:
        required = [self.artifact_dir / "model.pt", self.artifact_dir / "config.json"]
        if all(path.exists() for path in required):
            self.model, self.config, self.metrics, self.calibration = load_clinical_artifact(self.artifact_dir, device=self.device)
            self.available = True
            self.artifact_mode = "clinical_artifact"
            self.consumer_predictor = None
            return

        self.model = None
        self.config = {}
        self.metrics = {}
        self.calibration = {}
        self.available = False
        self.artifact_mode = "unavailable"
        if self.consumer_artifact_dir is not None:
            consumer_required = [self.consumer_artifact_dir / "model.pt", self.consumer_artifact_dir / "config.json"]
            if all(path.exists() for path in consumer_required):
                self.consumer_predictor = ScalpPredictor(
                    artifact_dir=self.consumer_artifact_dir,
                    low_confidence_threshold=self.low_confidence_threshold,
                )
                self.available = True
                self.artifact_mode = "consumer_fallback"

    def predict(
        self,
        images: list[ClinicalImagePayload],
        patient_context: dict[str, Any] | None = None,
        symptoms: dict[str, Any] | None = None,
        longitudinal: dict[str, Any] | None = None,
    ) -> ClinicalPredictionResult:
        if not self.available:
            raise ModelNotReadyError("Clinical model artifact is not available.")
        if self.artifact_mode == "clinical_artifact" and self.model is not None:
            return self._predict_clinical_artifact(images, patient_context, symptoms, longitudinal)
        if self.consumer_predictor is None:
            raise ModelNotReadyError("Clinical fallback model is not available.")
        return self._predict_consumer_fallback(images)

    def _predict_consumer_fallback(self, images: list[ClinicalImagePayload]) -> ClinicalPredictionResult:
        assert self.consumer_predictor is not None
        qualities = [estimate_image_quality(payload.image_bytes) for payload in images]
        per_image_predictions = [self.consumer_predictor.predict(payload.image_bytes) for payload in images]
        weights = [max(0.05, quality.score) for quality in qualities]
        total_weight = sum(weights) or 1.0

        profile: dict[str, int] = {}
        confidence: dict[str, float] = {}
        per_image_profiles = [prediction.profile for prediction in per_image_predictions]
        per_image_confidence = [prediction.confidence for prediction in per_image_predictions]
        for target_name in TARGET_NAMES:
            weighted_score = sum(
                prediction.profile[target_name] * weight
                for prediction, weight in zip(per_image_predictions, weights, strict=True)
            ) / total_weight
            profile[target_name] = int(round(weighted_score))
            confidence[target_name] = min(
                1.0,
                sum(
                    prediction.confidence[target_name] * weight
                    for prediction, weight in zip(per_image_predictions, weights, strict=True)
                )
                / total_weight,
            )

        quality_score = sum(quality.score for quality in qualities) / max(len(qualities), 1)
        review_required = (
            quality_score < 0.45
            or profile.get("interfollicular_erythema", 0) >= 3
            or profile.get("follicular_pustules", 0) >= 2
            or profile.get("hair_loss", 0) >= 3
        )
        review_score = max(quality_score if quality_score < 0.5 else 0.0, max(profile.values()) / 3.0)
        low_confidence = min(confidence.values()) < self.low_confidence_threshold if confidence else True
        return ClinicalPredictionResult(
            profile=profile,
            confidence=confidence,
            quality_score=round(quality_score, 4),
            quality_breakdown=qualities,
            review_required=review_required,
            review_score=round(review_score, 4),
            low_confidence=low_confidence,
            artifact_mode="consumer_fallback",
            model_version="consumer-compat",
            per_image_profiles=per_image_profiles,
            per_image_confidence=per_image_confidence,
        )

    def _predict_clinical_artifact(
        self,
        images: list[ClinicalImagePayload],
        patient_context: dict[str, Any] | None = None,
        symptoms: dict[str, Any] | None = None,
        longitudinal: dict[str, Any] | None = None,
    ) -> ClinicalPredictionResult:
        assert self.model is not None
        max_images = int(self.config.get("max_images", 4))
        image_size = int(self.config.get("image_size", 224))
        image_tensor = torch.zeros((1, max_images, 3, image_size, image_size), dtype=torch.float32, device=self.device)
        image_mask = torch.zeros((1, max_images), dtype=torch.bool, device=self.device)
        qualities: list[QualityAssessment] = []

        for index, payload in enumerate(images[:max_images]):
            pil_image = Image.open(BytesIO(payload.image_bytes)).convert("RGB")
            image_tensor[0, index] = image_to_tensor(pil_image, image_size=image_size).to(self.device)
            image_mask[0, index] = True
            qualities.append(estimate_image_quality(payload.image_bytes))

        structured_tensor = torch.tensor(
            [encode_structured_features(patient_context, symptoms)],
            dtype=torch.float32,
            device=self.device,
        )
        longitudinal_tensor = torch.tensor(
            [encode_longitudinal_features(longitudinal)],
            dtype=torch.float32,
            device=self.device,
        )

        with torch.inference_mode():
            raw_outputs = self.model(image_tensor, image_mask, structured_tensor, longitudinal_tensor)
        squeezed_outputs = {name: tensor.squeeze(0) for name, tensor in raw_outputs.items()}
        profile, confidence, model_quality_score, (review_required, review_score) = decode_clinical_outputs(
            squeezed_outputs,
            calibration=self.calibration,
        )
        heuristic_quality_score = sum(item.score for item in qualities) / max(len(qualities), 1)
        quality_score = round((model_quality_score + heuristic_quality_score) / 2.0, 4)
        low_confidence = min(confidence.values()) < self.low_confidence_threshold if confidence else True
        return ClinicalPredictionResult(
            profile=profile,
            confidence=confidence,
            quality_score=quality_score,
            quality_breakdown=qualities,
            review_required=review_required,
            review_score=review_score,
            low_confidence=low_confidence,
            artifact_mode="clinical_artifact",
            model_version=str(self.config.get("artifact_type", "clinical_multimodal_v1")),
            per_image_profiles=[],
            per_image_confidence=[],
        )
