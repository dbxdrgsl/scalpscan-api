from __future__ import annotations

import argparse
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONSUMER_MODEL_SOURCE = REPO_ROOT / "artifacts" / "models" / "latest"
DEFAULT_CLINICAL_MODEL_SOURCE = REPO_ROOT / "artifacts" / "models" / "clinical" / "latest"
DEFAULT_CATALOG_SOURCE = Path(r"D:\유형별 두피 이미지\notino-hair-llm-100-2026-03-25T10-13-29-359Z.json")
DEFAULT_OUTPUT_DIR = REPO_ROOT / "runtime_assets"


def _copy_required_files(source_dir: Path, target_dir: Path, extra_required: list[str] | None = None) -> None:
    required = ["model.pt", "config.json", "metrics.json", *(extra_required or [])]
    optional = ["training.json"]

    target_dir.mkdir(parents=True, exist_ok=True)
    for name in required:
        source_path = source_dir / name
        if not source_path.exists():
            raise SystemExit(f"Required model artifact not found: {source_path}")
        shutil.copy2(source_path, target_dir / name)

    for name in optional:
        source_path = source_dir / name
        if source_path.exists():
            shutil.copy2(source_path, target_dir / name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy deployable consumer and clinical assets into runtime_assets.")
    parser.add_argument("--consumer-model-source", type=Path, default=DEFAULT_CONSUMER_MODEL_SOURCE)
    parser.add_argument("--clinical-model-source", type=Path, default=DEFAULT_CLINICAL_MODEL_SOURCE)
    parser.add_argument("--catalog-source", type=Path, default=DEFAULT_CATALOG_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--skip-clinical", action="store_true")
    parser.add_argument("--skip-legacy-consumer-alias", action="store_true")
    args = parser.parse_args()

    if not args.consumer_model_source.exists():
        raise SystemExit(f"Consumer model source not found: {args.consumer_model_source}")
    if not args.catalog_source.exists():
        raise SystemExit(f"Catalog source not found: {args.catalog_source}")

    consumer_target = args.output_dir / "model_consumer"
    catalog_target = args.output_dir / "catalog"
    _copy_required_files(args.consumer_model_source, consumer_target)
    if not args.skip_legacy_consumer_alias:
        _copy_required_files(args.consumer_model_source, args.output_dir / "model")

    if not args.skip_clinical and args.clinical_model_source.exists():
        _copy_required_files(
            args.clinical_model_source,
            args.output_dir / "model_clinical",
            extra_required=["calibration.json"],
        )

    catalog_target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.catalog_source, catalog_target / "notino_products.json")

    print(f"Prepared runtime assets in {args.output_dir}")


if __name__ == "__main__":
    main()
