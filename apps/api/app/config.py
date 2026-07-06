from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
LOCAL_DATA_ROOT = Path(r"D:\유형별 두피 이미지")
LOCAL_CATALOG_NAME = "notino-hair-llm-100-2026-03-25T10-13-29-359Z.json"
DEFAULT_ALLOWED_ORIGINS = (
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "https://myhairscan.com",
    "https://www.myhairscan.com",
)


def _resolve_path_from_env(env_name: str, fallback: Path) -> Path:
    value = os.getenv(env_name)
    return Path(value) if value else fallback


def _has_model_artifact(path: Path) -> bool:
    return all((path / name).exists() for name in ("model.pt", "config.json"))


def _resolve_default_data_root() -> Path:
    repo_data_root = REPO_ROOT / "data" / "raw" / "scalp_images_ko"
    if LOCAL_DATA_ROOT.exists():
        return LOCAL_DATA_ROOT
    return repo_data_root


def _resolve_default_catalog_path() -> Path:
    runtime_catalog = REPO_ROOT / "runtime_assets" / "catalog" / "notino_products.json"
    local_catalog = LOCAL_DATA_ROOT / LOCAL_CATALOG_NAME
    if runtime_catalog.exists():
        return runtime_catalog
    if local_catalog.exists():
        return local_catalog
    return runtime_catalog


def _resolve_default_consumer_model_dir() -> Path:
    runtime_model_dir = REPO_ROOT / "runtime_assets" / "model_consumer"
    legacy_runtime_model_dir = REPO_ROOT / "runtime_assets" / "model"
    local_model_dir = REPO_ROOT / "artifacts" / "models" / "latest"
    if _has_model_artifact(runtime_model_dir):
        return runtime_model_dir
    if _has_model_artifact(legacy_runtime_model_dir):
        return legacy_runtime_model_dir
    return local_model_dir


def _resolve_default_clinical_model_dir() -> Path:
    runtime_model_dir = REPO_ROOT / "runtime_assets" / "model_clinical"
    local_model_dir = REPO_ROOT / "artifacts" / "models" / "clinical" / "latest"
    if _has_model_artifact(runtime_model_dir):
        return runtime_model_dir
    return local_model_dir


def _parse_allowed_origins() -> tuple[str, ...]:
    raw_value = os.getenv("SCALPSCAN_ALLOWED_ORIGINS")
    if not raw_value:
        return DEFAULT_ALLOWED_ORIGINS
    origins = tuple(origin.strip() for origin in raw_value.split(",") if origin.strip())
    return origins or DEFAULT_ALLOWED_ORIGINS


@dataclass(frozen=True)
class Settings:
    project_name: str = "ScalpScan API"
    api_prefix: str = "/v1"
    data_root: Path = field(default_factory=lambda: _resolve_path_from_env("SCALPSCAN_DATA_ROOT", _resolve_default_data_root()))
    catalog_path: Path = field(
        default_factory=lambda: _resolve_path_from_env("SCALPSCAN_CATALOG_PATH", _resolve_default_catalog_path())
    )
    consumer_model_dir: Path = field(
        default_factory=lambda: _resolve_path_from_env(
            "SCALPSCAN_CONSUMER_MODEL_DIR",
            _resolve_path_from_env("SCALPSCAN_MODEL_DIR", _resolve_default_consumer_model_dir()),
        )
    )
    clinical_model_dir: Path = field(
        default_factory=lambda: _resolve_path_from_env("SCALPSCAN_CLINICAL_MODEL_DIR", _resolve_default_clinical_model_dir())
    )
    low_confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("SCALPSCAN_LOW_CONFIDENCE_THRESHOLD", "0.55"))
    )
    default_top_k_products: int = field(default_factory=lambda: int(os.getenv("SCALPSCAN_TOP_K_PRODUCTS", "5")))
    cors_allowed_origins: tuple[str, ...] = field(default_factory=_parse_allowed_origins)

    @property
    def model_dir(self) -> Path:
        return self.consumer_model_dir


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
