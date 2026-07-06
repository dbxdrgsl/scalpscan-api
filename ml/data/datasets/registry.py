from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from typing import Iterable

from ml.data.datasets.base import DatasetAdapter, DatasetRegistryEntry


def _expand_path(value: str, registry_path: Path) -> Path:
    expanded = os.path.expandvars(value)
    path = Path(expanded)
    if path.is_absolute():
        return path
    return (registry_path.parent / path).resolve()


def build_default_registry_entry(data_root: Path) -> DatasetRegistryEntry:
    return DatasetRegistryEntry(
        dataset_id="scalp_ko_v1",
        adapter_class="ml.data.datasets.scalp_ko_v1.ScalpKoreanDatasetAdapter",
        data_path=data_root,
        enabled=True,
        dataset_version="v1",
        label_mapping_version="core_scalp6_v1",
        eligibility=["train", "validation", "external_holdout"],
    )


def load_registry_entries(registry_path: Path) -> list[DatasetRegistryEntry]:
    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    entries: list[DatasetRegistryEntry] = []
    for item in payload.get("datasets", []):
        entries.append(
            DatasetRegistryEntry(
                dataset_id=str(item["dataset_id"]),
                adapter_class=str(item["adapter_class"]),
                data_path=_expand_path(str(item["data_path"]), registry_path),
                enabled=bool(item.get("enabled", True)),
                dataset_version=str(item.get("dataset_version", "v1")),
                label_mapping_version=str(item.get("label_mapping_version", "core_scalp6_v1")),
                eligibility=[str(value) for value in item.get("eligibility", ["train", "validation"])],
                settings=dict(item.get("settings", {})),
            )
        )
    return entries


def resolve_adapter_class(adapter_class_path: str) -> type[DatasetAdapter]:
    module_name, class_name = adapter_class_path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    adapter_class = getattr(module, class_name)
    if not issubclass(adapter_class, DatasetAdapter):
        raise TypeError(f"{adapter_class_path} is not a DatasetAdapter.")
    return adapter_class


def iter_enabled_registry_entries(entries: Iterable[DatasetRegistryEntry]) -> list[DatasetRegistryEntry]:
    return [entry for entry in entries if entry.enabled]


def instantiate_adapter(entry: DatasetRegistryEntry) -> DatasetAdapter:
    adapter_class = resolve_adapter_class(entry.adapter_class)
    return adapter_class(entry)
