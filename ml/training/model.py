from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from ml.data.manifest.constants import TARGET_NAMES


@dataclass
class ModelConfig:
    image_size: int = 224
    base_channels: int = 32
    dropout: float = 0.2
    num_classes: int = 4


class OrdinalHead(nn.Module):
    def __init__(self, in_features: int, num_classes: int = 4) -> None:
        super().__init__()
        self.classifier = nn.Linear(in_features, num_classes - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)


class SixHeadOrdinalNet(nn.Module):
    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        channels = self.config.base_channels
        self.backbone = nn.Sequential(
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
            nn.Dropout(self.config.dropout),
        )
        feature_dim = channels * 4
        self.heads = nn.ModuleDict({name: OrdinalHead(feature_dim, self.config.num_classes) for name in TARGET_NAMES})

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(x)
        return {name: head(features) for name, head in self.heads.items()}


def ordinal_targets(targets: torch.Tensor, num_classes: int = 4) -> torch.Tensor:
    thresholds = torch.arange(num_classes - 1, device=targets.device)
    return (targets.unsqueeze(1) > thresholds.unsqueeze(0)).float()


def ordinal_loss(logits: torch.Tensor, targets: torch.Tensor, num_classes: int = 4) -> torch.Tensor:
    encoded = ordinal_targets(targets, num_classes=num_classes)
    return nn.functional.binary_cross_entropy_with_logits(logits, encoded)


def decode_ordinal_logits(logits: torch.Tensor) -> tuple[int, float]:
    threshold_probs = torch.sigmoid(logits)
    score = int((threshold_probs > 0.5).sum().item())
    confidence_terms = []
    for index, probability in enumerate(threshold_probs.tolist()):
        expected_true = index < score
        confidence_terms.append(probability if expected_true else (1.0 - probability))
    confidence = float(sum(confidence_terms) / len(confidence_terms)) if confidence_terms else 0.0
    return score, confidence


def decode_batch(outputs: dict[str, torch.Tensor]) -> tuple[dict[str, list[int]], dict[str, list[float]]]:
    predictions: dict[str, list[int]] = {}
    confidences: dict[str, list[float]] = {}
    for target_name, logits in outputs.items():
        scores: list[int] = []
        score_confidences: list[float] = []
        for row_logits in logits:
            score, confidence = decode_ordinal_logits(row_logits)
            scores.append(score)
            score_confidences.append(confidence)
        predictions[target_name] = scores
        confidences[target_name] = score_confidences
    return predictions, confidences


def model_config_to_dict(config: ModelConfig) -> dict[str, Any]:
    return {
        "image_size": config.image_size,
        "base_channels": config.base_channels,
        "dropout": config.dropout,
        "num_classes": config.num_classes,
        "targets": TARGET_NAMES,
    }
