from __future__ import annotations

import tempfile
from pathlib import Path

from apps.api.app import config as config_module
from apps.api.app.services import clinical_analyzer as clinical_service_module
from ml.clinical.evaluation.calibration import build_default_calibration_bundle
from ml.clinical.inference.artifact import save_clinical_artifact
from ml.clinical.training.model import ClinicalModelConfig, ClinicalMultimodalNet


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _clear_caches() -> None:
    config_module.get_settings.cache_clear()
    clinical_service_module.get_clinical_analysis_service.cache_clear()


def test_clinical_service_uses_consumer_fallback_when_clinical_artifact_is_missing(monkeypatch):
    consumer_dir = _repo_root() / "runtime_assets" / "model"
    with tempfile.TemporaryDirectory() as tmpdir:
        monkeypatch.setenv("SCALPSCAN_CONSUMER_MODEL_DIR", str(consumer_dir))
        monkeypatch.setenv("SCALPSCAN_CLINICAL_MODEL_DIR", str(Path(tmpdir) / "missing"))
        _clear_caches()

        service = clinical_service_module.ClinicalAnalysisService()

        assert service.predictor.available is True
        assert service.predictor.artifact_mode == "consumer_fallback"


def test_clinical_service_prefers_clinical_artifact_when_available(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        clinical_dir = Path(tmpdir) / "clinical"
        consumer_dir = Path(tmpdir) / "consumer-missing"
        save_clinical_artifact(
            clinical_dir,
            ClinicalMultimodalNet(ClinicalModelConfig(image_size=64, max_images=2)),
            metrics={"accuracy": 0.5},
            calibration=build_default_calibration_bundle(),
        )
        monkeypatch.setenv("SCALPSCAN_CONSUMER_MODEL_DIR", str(consumer_dir))
        monkeypatch.setenv("SCALPSCAN_CLINICAL_MODEL_DIR", str(clinical_dir))
        _clear_caches()

        service = clinical_service_module.ClinicalAnalysisService()

        assert service.predictor.available is True
        assert service.predictor.artifact_mode == "clinical_artifact"


def test_clinical_service_boots_when_both_consumer_and_clinical_artifacts_exist(monkeypatch):
    consumer_dir = _repo_root() / "runtime_assets" / "model"
    with tempfile.TemporaryDirectory() as tmpdir:
        clinical_dir = Path(tmpdir) / "clinical"
        save_clinical_artifact(
            clinical_dir,
            ClinicalMultimodalNet(ClinicalModelConfig(image_size=64, max_images=2)),
            metrics={"accuracy": 0.5},
            calibration=build_default_calibration_bundle(),
        )
        monkeypatch.setenv("SCALPSCAN_CONSUMER_MODEL_DIR", str(consumer_dir))
        monkeypatch.setenv("SCALPSCAN_CLINICAL_MODEL_DIR", str(clinical_dir))
        _clear_caches()

        service = clinical_service_module.ClinicalAnalysisService()

        assert service.predictor.available is True
        assert service.predictor.artifact_mode == "clinical_artifact"
