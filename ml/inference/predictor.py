from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image
import torch

from ml.data.manifest.constants import TARGET_NAMES
from ml.inference.artifact import load_artifact
from ml.training.dataset import image_to_tensor
from ml.training.model import decode_ordinal_logits


class ModelNotReadyError(RuntimeError):
    pass


@dataclass
class PredictionResult:
    profile: dict[str, int]
    confidence: dict[str, float]
    low_confidence: bool


class ScalpPredictor:
    def __init__(self, artifact_dir: Path, low_confidence_threshold: float = 0.55) -> None:
        self.artifact_dir = artifact_dir
        self.low_confidence_threshold = low_confidence_threshold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.config: dict[str, Any] = {}
        self.metrics: dict[str, Any] = {}
        self.available = False
        self.reload()

    def reload(self) -> None:
        required = [self.artifact_dir / "model.pt", self.artifact_dir / "config.json"]
        if not all(path.exists() for path in required):
            self.available = False
            self.model = None
            self.config = {}
            self.metrics = {}
            return
        self.model, self.config, self.metrics = load_artifact(self.artifact_dir, device=self.device)
        self.available = True

    def predict(self, image_bytes: bytes) -> PredictionResult:
        if not self.available or self.model is None:
            raise ModelNotReadyError("Model artifact is not available.")

        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        image_size = int(self.config.get("image_size", 224))
        tensor = image_to_tensor(image, image_size=image_size).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            outputs = self.model(tensor)

        profile: dict[str, int] = {}
        confidence: dict[str, float] = {}
        for target_name in TARGET_NAMES:
            score, score_confidence = decode_ordinal_logits(outputs[target_name].squeeze(0))
            profile[target_name] = score
            confidence[target_name] = score_confidence

        low_confidence = min(confidence.values()) < self.low_confidence_threshold if confidence else True
        return PredictionResult(profile=profile, confidence=confidence, low_confidence=low_confidence)
