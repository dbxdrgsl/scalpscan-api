from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.clinical.training.train import ClinicalTrainConfig, train_clinical_model
from ml.training.train import TrainConfig, train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ScalpScan consumer or clinical models.")
    parser.add_argument("--mode", choices=("consumer", "clinical"), default="consumer")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-images", type=int, default=4)
    args = parser.parse_args()

    import torch

    chosen_device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "clinical":
        metrics = train_clinical_model(
            ClinicalTrainConfig(
                manifest_path=args.manifest,
                artifact_dir=args.artifact_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                image_size=args.image_size,
                max_images=args.max_images,
                num_workers=args.num_workers,
                device=chosen_device,
            )
        )
    else:
        metrics = train_model(
            TrainConfig(
                manifest_path=args.manifest,
                artifact_dir=args.artifact_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                image_size=args.image_size,
                num_workers=args.num_workers,
                device=chosen_device,
                resume=args.resume,
            )
        )
    print("Validation metrics:", metrics)


if __name__ == "__main__":
    main()
