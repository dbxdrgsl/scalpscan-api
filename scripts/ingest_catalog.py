from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from catalog.loaders.notino import load_notino_catalog


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize the product catalog into a compact JSON payload.")
    parser.add_argument(
        "--catalog",
        type=Path,
        default=Path(
            os.getenv(
                "SCALPSCAN_CATALOG_PATH",
                r"D:\유형별 두피 이미지\notino-hair-llm-100-2026-03-25T10-13-29-359Z.json",
            )
        ),
    )
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "catalog" / "catalog_normalized.json")
    args = parser.parse_args()

    products = load_notino_catalog(args.catalog)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps([product.__dict__ for product in products], indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Normalized {len(products)} products into {args.output}")


if __name__ == "__main__":
    main()
