from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    project_name: str = "ScalpScan API"
    api_prefix: str = "/v1"
    data_root: Path = Path(os.getenv("SCALPSCAN_DATA_ROOT", r"D:\유형별 두피 이미지"))
    catalog_path: Path = Path(
        os.getenv(
            "SCALPSCAN_CATALOG_PATH",
            r"D:\유형별 두피 이미지\notino-hair-llm-100-2026-03-25T10-13-29-359Z.json",
        )
    )
    model_dir: Path = Path(os.getenv("SCALPSCAN_MODEL_DIR", r"artifacts\models\latest"))
    low_confidence_threshold: float = float(os.getenv("SCALPSCAN_LOW_CONFIDENCE_THRESHOLD", "0.55"))
    default_top_k_products: int = int(os.getenv("SCALPSCAN_TOP_K_PRODUCTS", "5"))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
