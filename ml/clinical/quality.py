from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class QualityAssessment:
    score: float
    brightness: float
    contrast: float
    sharpness: float

    @property
    def low_quality(self) -> bool:
        return self.score < 0.45


def estimate_image_quality(image_bytes: bytes) -> QualityAssessment:
    image = Image.open(BytesIO(image_bytes)).convert("L").resize((160, 160))
    arr = np.asarray(image, dtype=np.float32) / 255.0

    brightness = float(arr.mean())
    contrast = float(arr.std())
    vertical = np.abs(np.diff(arr, axis=0)).mean() if arr.shape[0] > 1 else 0.0
    horizontal = np.abs(np.diff(arr, axis=1)).mean() if arr.shape[1] > 1 else 0.0
    sharpness = float((vertical + horizontal) / 2.0)

    brightness_score = max(0.0, 1.0 - abs(brightness - 0.55) / 0.55)
    contrast_score = min(1.0, contrast / 0.25)
    sharpness_score = min(1.0, sharpness / 0.12)
    score = float((brightness_score + contrast_score + sharpness_score) / 3.0)
    return QualityAssessment(
        score=round(score, 4),
        brightness=round(brightness, 4),
        contrast=round(contrast, 4),
        sharpness=round(sharpness, 4),
    )
