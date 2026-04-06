from __future__ import annotations

from importlib import reload

from apps.api.app import config as config_module


def test_runtime_defaults_prefer_repo_assets(monkeypatch):
    monkeypatch.delenv("SCALPSCAN_DATA_ROOT", raising=False)
    monkeypatch.delenv("SCALPSCAN_CATALOG_PATH", raising=False)
    monkeypatch.delenv("SCALPSCAN_MODEL_DIR", raising=False)
    monkeypatch.delenv("SCALPSCAN_ALLOWED_ORIGINS", raising=False)
    reload(config_module)
    config_module.get_settings.cache_clear()

    settings = config_module.get_settings()

    assert settings.catalog_path.name == "notino_products.json"
    assert settings.model_dir.name == "model"
    assert "https://myhairscan.com" in settings.cors_allowed_origins


def test_allowed_origins_can_be_overridden(monkeypatch):
    monkeypatch.setenv("SCALPSCAN_ALLOWED_ORIGINS", "https://myhairscan.com,https://app.myhairscan.com")
    reload(config_module)
    config_module.get_settings.cache_clear()

    settings = config_module.get_settings()

    assert settings.cors_allowed_origins == (
        "https://myhairscan.com",
        "https://app.myhairscan.com",
    )
