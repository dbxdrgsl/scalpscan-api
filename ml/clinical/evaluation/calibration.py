from __future__ import annotations

from typing import Any

from ml.data.manifest.constants import TARGET_NAMES


def build_default_calibration_bundle(mae: float = 0.0) -> dict[str, Any]:
    base_temperature = max(0.85, min(1.5, 1.0 + float(mae) * 0.25))
    return {
        "target_temperatures": {target_name: round(base_temperature, 4) for target_name in TARGET_NAMES},
        "quality_temperature": 1.0,
        "review_temperature": 1.0,
    }
