from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from ml.clinical.training.model import ClinicalModelConfig, ClinicalMultimodalNet, clinical_model_config_to_dict


def _json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def save_clinical_artifact(
    artifact_dir: Path,
    model: ClinicalMultimodalNet,
    metrics: dict[str, Any] | None = None,
    calibration: dict[str, Any] | None = None,
    extra_config: dict[str, Any] | None = None,
) -> None:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    config = {"artifact_type": "clinical_multimodal_v1", **clinical_model_config_to_dict(model.config)}
    if extra_config:
        config.update(_json_ready(extra_config))

    torch.save(model.state_dict(), artifact_dir / "model.pt")
    (artifact_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (artifact_dir / "metrics.json").write_text(json.dumps(metrics or {}, indent=2), encoding="utf-8")
    (artifact_dir / "calibration.json").write_text(json.dumps(calibration or {}, indent=2), encoding="utf-8")


def load_clinical_artifact(
    artifact_dir: Path,
    device: str | torch.device = "cpu",
) -> tuple[ClinicalMultimodalNet, dict[str, Any], dict[str, Any], dict[str, Any]]:
    config_path = artifact_dir / "config.json"
    model_path = artifact_dir / "model.pt"
    metrics_path = artifact_dir / "metrics.json"
    calibration_path = artifact_dir / "calibration.json"

    config = json.loads(config_path.read_text(encoding="utf-8"))
    model_config = ClinicalModelConfig(
        image_size=int(config.get("image_size", 224)),
        max_images=int(config.get("max_images", 4)),
        base_channels=int(config.get("base_channels", 32)),
        image_feature_dim=int(config.get("image_feature_dim", 128)),
        structured_hidden_dim=int(config.get("structured_hidden_dim", 64)),
        longitudinal_hidden_dim=int(config.get("longitudinal_hidden_dim", 48)),
        fusion_hidden_dim=int(config.get("fusion_hidden_dim", 192)),
        dropout=float(config.get("dropout", 0.25)),
        num_classes=int(config.get("num_classes", 4)),
        structured_feature_count=int(config.get("structured_feature_count", 16)),
        longitudinal_feature_count=int(config.get("longitudinal_feature_count", 9)),
        image_encoder_name=str(config.get("image_encoder_name", "lightweight_cnn")),
        pretrained_encoder_requested=bool(config.get("pretrained_encoder_requested", True)),
        pretrained_encoder_loaded=bool(config.get("pretrained_encoder_loaded", False)),
    )
    model = ClinicalMultimodalNet(model_config)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    calibration = json.loads(calibration_path.read_text(encoding="utf-8")) if calibration_path.exists() else {}
    return model, config, metrics, calibration
