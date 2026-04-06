from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from ml.training.model import ModelConfig, SixHeadOrdinalNet, model_config_to_dict


def _json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def save_artifact(
    artifact_dir: Path,
    model: SixHeadOrdinalNet,
    metrics: dict[str, Any] | None = None,
    extra_config: dict[str, Any] | None = None,
) -> None:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    config = model_config_to_dict(model.config)
    if extra_config:
        config.update(_json_ready(extra_config))

    torch.save(model.state_dict(), artifact_dir / "model.pt")
    (artifact_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (artifact_dir / "metrics.json").write_text(json.dumps(metrics or {}, indent=2), encoding="utf-8")


def load_artifact(
    artifact_dir: Path,
    device: str | torch.device = "cpu",
) -> tuple[SixHeadOrdinalNet, dict[str, Any], dict[str, Any]]:
    config_path = artifact_dir / "config.json"
    model_path = artifact_dir / "model.pt"
    metrics_path = artifact_dir / "metrics.json"

    config = json.loads(config_path.read_text(encoding="utf-8"))
    model_config = ModelConfig(
        image_size=int(config.get("image_size", 224)),
        base_channels=int(config.get("base_channels", 32)),
        dropout=float(config.get("dropout", 0.2)),
        num_classes=int(config.get("num_classes", 4)),
    )
    model = SixHeadOrdinalNet(model_config)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    return model, config, metrics
