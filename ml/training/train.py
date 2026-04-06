from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ml.data.manifest.constants import TARGET_NAMES
from ml.evaluation.metrics import average_metrics, compute_head_metrics
from ml.inference.artifact import save_artifact
from ml.training.dataset import ScalpManifestDataset, load_manifest_rows
from ml.training.model import ModelConfig, SixHeadOrdinalNet, decode_batch, ordinal_loss


@dataclass
class TrainConfig:
    manifest_path: Path
    artifact_dir: Path
    image_size: int = 224
    batch_size: int = 16
    epochs: int = 5
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    base_channels: int = 32
    dropout: float = 0.2
    num_workers: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def _evaluate(
    model: SixHeadOrdinalNet,
    rows: list[dict[str, str]],
    image_size: int,
    batch_size: int,
    device: str,
    num_workers: int,
) -> dict[str, float]:
    if not rows:
        return {"accuracy": 0.0, "mae": 0.0}

    dataset = ScalpManifestDataset(rows, image_size=image_size)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=device == "cuda")
    expected = {target_name: [] for target_name in TARGET_NAMES}
    predicted = {target_name: [] for target_name in TARGET_NAMES}

    model.eval()
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device)
            outputs = model(images)
            batch_predictions, _ = decode_batch(outputs)
            for target_name in TARGET_NAMES:
                predicted[target_name].extend(batch_predictions[target_name])
                expected[target_name].extend(targets[target_name].tolist())

    return average_metrics(compute_head_metrics(predicted, expected))


def train_model(config: TrainConfig) -> dict[str, float]:
    train_rows = load_manifest_rows(config.manifest_path, split="train")
    validation_rows = load_manifest_rows(config.manifest_path, split="validation")
    if not train_rows:
        raise ValueError("No train rows found in manifest.")

    model = SixHeadOrdinalNet(
        ModelConfig(
            image_size=config.image_size,
            base_channels=config.base_channels,
            dropout=config.dropout,
            num_classes=4,
        )
    )
    model.to(config.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    train_dataset = ScalpManifestDataset(train_rows, image_size=config.image_size)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.device == "cuda",
    )

    model.train()
    for _ in range(config.epochs):
        for images, targets in train_loader:
            images = images.to(config.device)
            targets = {name: value.to(config.device) for name, value in targets.items()}
            optimizer.zero_grad()
            outputs = model(images)
            loss = sum(ordinal_loss(outputs[target_name], targets[target_name]) for target_name in TARGET_NAMES)
            loss.backward()
            optimizer.step()

    metrics = _evaluate(
        model,
        validation_rows,
        image_size=config.image_size,
        batch_size=config.batch_size,
        device=config.device,
        num_workers=config.num_workers,
    )
    save_artifact(
        config.artifact_dir,
        model,
        metrics=metrics,
        extra_config={
            "manifest_path": str(config.manifest_path),
            "training": {key: str(value) if isinstance(value, Path) else value for key, value in asdict(config).items()},
        },
    )
    (config.artifact_dir / "training.json").write_text(
        json.dumps(asdict(config), indent=2, default=str),
        encoding="utf-8",
    )
    return metrics
