from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from ml.clinical.features import LONGITUDINAL_FEATURE_NAMES, STRUCTURED_FEATURE_NAMES
from ml.data.manifest.constants import TARGET_NAMES
from ml.training.model import OrdinalHead, decode_ordinal_logits


@dataclass
class ClinicalModelConfig:
    image_size: int = 224
    max_images: int = 4
    base_channels: int = 32
    image_feature_dim: int = 128
    structured_hidden_dim: int = 64
    longitudinal_hidden_dim: int = 48
    fusion_hidden_dim: int = 192
    dropout: float = 0.25
    num_classes: int = 4
    structured_feature_count: int = len(STRUCTURED_FEATURE_NAMES)
    longitudinal_feature_count: int = len(LONGITUDINAL_FEATURE_NAMES)
    image_encoder_name: str = "lightweight_cnn"
    pretrained_encoder_requested: bool = True
    pretrained_encoder_loaded: bool = False


class LightweightClinicalImageEncoder(nn.Module):
    def __init__(self, config: ClinicalModelConfig) -> None:
        super().__init__()
        channels = config.base_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels * 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels * 2, channels * 4, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(channels * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels * 4, channels * 4, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(channels * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels * 4, config.image_feature_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class ClinicalMultimodalNet(nn.Module):
    def __init__(self, config: ClinicalModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ClinicalModelConfig()
        self.image_encoder = LightweightClinicalImageEncoder(self.config)
        self.structured_encoder = nn.Sequential(
            nn.Linear(self.config.structured_feature_count, self.config.structured_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.config.dropout),
        )
        self.longitudinal_encoder = nn.Sequential(
            nn.Linear(self.config.longitudinal_feature_count, self.config.longitudinal_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.config.dropout),
        )
        fusion_input_dim = self.config.image_feature_dim + self.config.structured_hidden_dim + self.config.longitudinal_hidden_dim + 3
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, self.config.fusion_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.config.dropout),
        )
        self.ordinal_heads = nn.ModuleDict(
            {target_name: OrdinalHead(self.config.fusion_hidden_dim, self.config.num_classes) for target_name in TARGET_NAMES}
        )
        self.quality_head = nn.Linear(self.config.fusion_hidden_dim, 1)
        self.review_head = nn.Linear(self.config.fusion_hidden_dim, 1)

    def _encode_images(self, images: torch.Tensor, image_mask: torch.Tensor) -> torch.Tensor:
        batch_size, max_images, channels, height, width = images.shape
        flat_images = images.view(batch_size * max_images, channels, height, width)
        encoded = self.image_encoder(flat_images).view(batch_size, max_images, -1)
        mask = image_mask.unsqueeze(-1).float()
        total = mask.sum(dim=1).clamp_min(1.0)
        return (encoded * mask).sum(dim=1) / total

    def forward(
        self,
        images: torch.Tensor,
        image_mask: torch.Tensor,
        structured_features: torch.Tensor,
        longitudinal_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        image_repr = self._encode_images(images, image_mask)
        structured_repr = self.structured_encoder(structured_features)
        longitudinal_repr = self.longitudinal_encoder(longitudinal_features)
        modality_presence = torch.stack(
            [
                image_mask.any(dim=1).float(),
                (structured_features.abs().sum(dim=1) > 0).float(),
                (longitudinal_features.abs().sum(dim=1) > 0).float(),
            ],
            dim=1,
        )
        fused = self.fusion(torch.cat([image_repr, structured_repr, longitudinal_repr, modality_presence], dim=1))
        outputs = {target_name: head(fused) for target_name, head in self.ordinal_heads.items()}
        outputs["quality"] = self.quality_head(fused).squeeze(-1)
        outputs["review_required"] = self.review_head(fused).squeeze(-1)
        return outputs


def clinical_model_config_to_dict(config: ClinicalModelConfig) -> dict[str, Any]:
    return {
        "image_size": config.image_size,
        "max_images": config.max_images,
        "base_channels": config.base_channels,
        "image_feature_dim": config.image_feature_dim,
        "structured_hidden_dim": config.structured_hidden_dim,
        "longitudinal_hidden_dim": config.longitudinal_hidden_dim,
        "fusion_hidden_dim": config.fusion_hidden_dim,
        "dropout": config.dropout,
        "num_classes": config.num_classes,
        "structured_feature_count": config.structured_feature_count,
        "longitudinal_feature_count": config.longitudinal_feature_count,
        "image_encoder_name": config.image_encoder_name,
        "pretrained_encoder_requested": config.pretrained_encoder_requested,
        "pretrained_encoder_loaded": config.pretrained_encoder_loaded,
        "targets": TARGET_NAMES,
    }


def decode_quality_logit(logit: torch.Tensor, temperature: float = 1.0) -> float:
    value = torch.sigmoid(logit / max(temperature, 1e-4)).item()
    return float(max(0.0, min(1.0, value)))


def decode_review_logit(logit: torch.Tensor, temperature: float = 1.0) -> tuple[bool, float]:
    probability = torch.sigmoid(logit / max(temperature, 1e-4)).item()
    return bool(probability >= 0.5), float(probability)


def decode_clinical_outputs(
    outputs: dict[str, torch.Tensor],
    calibration: dict[str, Any] | None = None,
) -> tuple[dict[str, int], dict[str, float], float, tuple[bool, float]]:
    calibration = calibration or {}
    target_temperatures = calibration.get("target_temperatures", {})
    profile: dict[str, int] = {}
    confidence: dict[str, float] = {}
    for target_name in TARGET_NAMES:
        temperature = float(target_temperatures.get(target_name, 1.0))
        score, score_confidence = decode_ordinal_logits(outputs[target_name] / max(temperature, 1e-4))
        profile[target_name] = score
        confidence[target_name] = score_confidence
    quality_score = decode_quality_logit(outputs["quality"], float(calibration.get("quality_temperature", 1.0)))
    review = decode_review_logit(outputs["review_required"], float(calibration.get("review_temperature", 1.0)))
    return profile, confidence, quality_score, review
