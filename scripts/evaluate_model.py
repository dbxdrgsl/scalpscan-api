from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.evaluation.metrics import average_metrics, compute_head_metrics
from ml.inference.artifact import load_artifact
from ml.training.dataset import ScalpManifestDataset, load_manifest_rows
from ml.data.manifest.constants import TARGET_NAMES
from ml.training.model import decode_batch
from torch.utils.data import DataLoader
import torch


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved model artifact against a manifest split.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--split", type=str, default="validation")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, config, _ = load_artifact(args.artifact_dir, device=device)
    rows = load_manifest_rows(args.manifest, split=args.split)
    dataset = ScalpManifestDataset(rows, image_size=int(config.get("image_size", 224)))
    loader = DataLoader(dataset, batch_size=args.batch_size)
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

    metrics = average_metrics(compute_head_metrics(predicted, expected))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
