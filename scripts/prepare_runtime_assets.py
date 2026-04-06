from __future__ import annotations

import argparse
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_SOURCE = REPO_ROOT / "artifacts" / "models" / "latest"
DEFAULT_CATALOG_SOURCE = Path(r"D:\유형별 두피 이미지\notino-hair-llm-100-2026-03-25T10-13-29-359Z.json")
DEFAULT_OUTPUT_DIR = REPO_ROOT / "runtime_assets"


def _copy_required_files(source_dir: Path, target_dir: Path) -> None:
    required = ["model.pt", "config.json", "metrics.json"]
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
    parser = argparse.ArgumentParser(description="Copy deployable model and catalog files into runtime_assets.")
    parser.add_argument("--model-source", type=Path, default=DEFAULT_MODEL_SOURCE)
    parser.add_argument("--catalog-source", type=Path, default=DEFAULT_CATALOG_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if not args.model_source.exists():
        raise SystemExit(f"Model source not found: {args.model_source}")
    if not args.catalog_source.exists():
        raise SystemExit(f"Catalog source not found: {args.catalog_source}")

    model_target = args.output_dir / "model"
    catalog_target = args.output_dir / "catalog"

    _copy_required_files(args.model_source, model_target)
    catalog_target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.catalog_source, catalog_target / "notino_products.json")

    print(f"Prepared runtime assets in {args.output_dir}")


if __name__ == "__main__":
    main()
