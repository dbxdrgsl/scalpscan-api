from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ml.data.manifest.constants import TARGET_NAMES


def _normalize_json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _normalize_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_json_value(item) for item in value]
    return value


@dataclass(frozen=True)
class DatasetRegistryEntry:
    dataset_id: str
    adapter_class: str
    data_path: Path
    enabled: bool = True
    dataset_version: str = "v1"
    label_mapping_version: str = "core_scalp6_v1"
    eligibility: list[str] = field(default_factory=lambda: ["train", "validation"])
    settings: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CanonicalDatasetRecord:
    dataset_id: str
    sample_id: str
    patient_id: str
    site_id: str
    images: list[dict[str, Any]]
    image_descriptors: list[dict[str, Any]]
    labels: dict[str, int]
    label_mask: dict[str, bool]
    questionnaire: dict[str, Any]
    symptoms: dict[str, Any]
    longitudinal: dict[str, Any]
    clinician_annotations: dict[str, Any]
    provenance: dict[str, Any]
    split_group: str

    def to_dict(self) -> dict[str, Any]:
        return _normalize_json_value(asdict(self))

    @classmethod
    def from_payload(cls, payload: dict[str, Any], dataset_id: str | None = None) -> "CanonicalDatasetRecord":
        labels = {name: int(payload.get("labels", {}).get(name, 0)) for name in TARGET_NAMES}
        label_mask_payload = payload.get("label_mask", {})
        label_mask = {name: bool(label_mask_payload.get(name, name in payload.get("labels", {}))) for name in TARGET_NAMES}
        return cls(
            dataset_id=dataset_id or str(payload.get("dataset_id", "")),
            sample_id=str(payload.get("sample_id", "")),
            patient_id=str(payload.get("patient_id", payload.get("split_group", ""))),
            site_id=str(payload.get("site_id", "")),
            images=[dict(item) for item in payload.get("images", [])],
            image_descriptors=[dict(item) for item in payload.get("image_descriptors", [])],
            labels=labels,
            label_mask=label_mask,
            questionnaire=dict(payload.get("questionnaire", {})),
            symptoms=dict(payload.get("symptoms", {})),
            longitudinal=dict(payload.get("longitudinal", {})),
            clinician_annotations=dict(payload.get("clinician_annotations", {})),
            provenance=dict(payload.get("provenance", {})),
            split_group=str(payload.get("split_group", payload.get("patient_id", ""))),
        )


class DatasetAdapter(ABC):
    def __init__(self, entry: DatasetRegistryEntry) -> None:
        self.entry = entry

    @abstractmethod
    def build_records(self) -> tuple[list[CanonicalDatasetRecord], dict[str, Any]]:
        raise NotImplementedError
