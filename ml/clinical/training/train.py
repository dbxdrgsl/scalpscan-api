from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from ml.clinical.evaluation.calibration import build_default_calibration_bundle
from ml.clinical.inference.artifact import save_clinical_artifact
from ml.clinical.training.dataset import ClinicalManifestDataset, dataset_sampling_weights, load_canonical_records
from ml.clinical.training.model import ClinicalModelConfig, ClinicalMultimodalNet
from ml.data.manifest.constants import TARGET_NAMES
from ml.evaluation.metrics import average_metrics, compute_head_metrics
from ml.training.model import decode_ordinal_logits, ordinal_loss


@dataclass
class ClinicalTrainConfig:
    manifest_path: Path
    artifact_dir: Path
    image_size: int = 224
    max_images: int = 4
    batch_size: int = 8
    epochs: int = 3
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    base_channels: int = 32
    dropout: float = 0.25
    num_workers: int = 0
    modality_dropout: float = 0.15
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def _json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def _apply_modality_dropout(batch: dict[str, Any], probability: float) -> dict[str, Any]:
    if probability <= 0:
        return batch
    image_mask = batch["image_mask"].clone()
    structured_features = batch["structured_features"].clone()
    longitudinal_features = batch["longitudinal_features"].clone()
    batch_size = image_mask.shape[0]
    random_values = torch.rand(batch_size, device=image_mask.device)
    image_mask[random_values < probability / 3.0] = False
    structured_features[(random_values >= probability / 3.0) & (random_values < 2 * probability / 3.0)] = 0.0
    longitudinal_features[(random_values >= 2 * probability / 3.0) & (random_values < probability)] = 0.0
    return {
        **batch,
        "image_mask": image_mask,
        "structured_features": structured_features,
        "longitudinal_features": longitudinal_features,
    }


def _evaluate(
    model: ClinicalMultimodalNet,
    rows: list[dict[str, Any]],
    config: ClinicalTrainConfig,
) -> dict[str, float]:
    if not rows:
        return {"accuracy": 0.0, "mae": 0.0, "quality_mae": 0.0, "review_accuracy": 0.0}

    dataset = ClinicalManifestDataset(rows, image_size=config.image_size, max_images=config.max_images)
    loader = DataLoader(dataset, batch_size=config.batch_size, num_workers=config.num_workers, shuffle=False)
    expected = {target_name: [] for target_name in TARGET_NAMES}
    predicted = {target_name: [] for target_name in TARGET_NAMES}
    quality_errors: list[float] = []
    review_hits: list[float] = []

    model.eval()
    with torch.inference_mode():
        for batch in loader:
            outputs = model(
                batch["images"].to(config.device),
                batch["image_mask"].to(config.device),
                batch["structured_features"].to(config.device),
                batch["longitudinal_features"].to(config.device),
            )
            for target_name in TARGET_NAMES:
                valid_mask = batch["label_mask"][target_name].bool()
                if not valid_mask.any():
                    continue
                logits = outputs[target_name][valid_mask.to(config.device)]
                labels = batch["targets"][target_name][valid_mask].tolist()
                predicted[target_name].extend(decode_ordinal_logits(row_logits)[0] for row_logits in logits)
                expected[target_name].extend(labels)
            quality_pred = torch.sigmoid(outputs["quality"]).cpu()
            quality_errors.extend(torch.abs(quality_pred - batch["quality_target"]).tolist())
            review_pred = (torch.sigmoid(outputs["review_required"]).cpu() >= 0.5).float()
            review_hits.extend((review_pred == batch["review_target"]).float().tolist())

    filtered_predicted = {name: values for name, values in predicted.items() if values}
    filtered_expected = {name: expected[name] for name in filtered_predicted}
    base_metrics = average_metrics(compute_head_metrics(filtered_predicted, filtered_expected)) if filtered_predicted else {"accuracy": 0.0, "mae": 0.0}
    base_metrics["quality_mae"] = sum(quality_errors) / max(len(quality_errors), 1)
    base_metrics["review_accuracy"] = sum(review_hits) / max(len(review_hits), 1)
    return base_metrics


def train_clinical_model(config: ClinicalTrainConfig) -> dict[str, float]:
    train_rows = load_canonical_records(config.manifest_path, split="train")
    validation_rows = load_canonical_records(config.manifest_path, split="validation")
    if not train_rows:
        raise ValueError("No clinical training rows found in canonical manifest.")

    model = ClinicalMultimodalNet(
        ClinicalModelConfig(
            image_size=config.image_size,
            max_images=config.max_images,
            base_channels=config.base_channels,
            dropout=config.dropout,
        )
    ).to(config.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    train_dataset = ClinicalManifestDataset(train_rows, image_size=config.image_size, max_images=config.max_images)
    sampler = WeightedRandomSampler(dataset_sampling_weights(train_rows), num_samples=len(train_rows), replacement=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        sampler=sampler,
        num_workers=config.num_workers,
    )

    for _epoch in range(config.epochs):
        model.train()
        for raw_batch in train_loader:
            batch = _apply_modality_dropout(raw_batch, config.modality_dropout)
            images = batch["images"].to(config.device)
            image_mask = batch["image_mask"].to(config.device)
            structured_features = batch["structured_features"].to(config.device)
            longitudinal_features = batch["longitudinal_features"].to(config.device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(images, image_mask, structured_features, longitudinal_features)

            loss = torch.tensor(0.0, device=config.device)
            for target_name in TARGET_NAMES:
                valid_mask = batch["label_mask"][target_name].to(config.device).bool()
                if valid_mask.any():
                    loss = loss + ordinal_loss(outputs[target_name][valid_mask], batch["targets"][target_name].to(config.device)[valid_mask])
            quality_target = batch["quality_target"].to(config.device)
            review_target = batch["review_target"].to(config.device)
            loss = loss + torch.nn.functional.mse_loss(torch.sigmoid(outputs["quality"]), quality_target)
            loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(outputs["review_required"], review_target)
            loss.backward()
            optimizer.step()

    metrics = _evaluate(model, validation_rows, config)
    calibration = build_default_calibration_bundle(metrics.get("mae", 0.0))
    save_clinical_artifact(
        config.artifact_dir,
        model,
        metrics=metrics,
        calibration=calibration,
        extra_config={
            "manifest_path": str(config.manifest_path),
            "training": _json_ready(asdict(config)),
        },
    )
    (config.artifact_dir / "training.json").write_text(
        json.dumps(_json_ready(asdict(config)), indent=2),
        encoding="utf-8",
    )
    return metrics
