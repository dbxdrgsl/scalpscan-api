from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ml.data.datasets.base import CanonicalDatasetRecord, DatasetRegistryEntry
from ml.data.datasets.registry import (
    build_default_registry_entry,
    instantiate_adapter,
    iter_enabled_registry_entries,
    load_registry_entries,
)
from ml.data.manifest.constants import TARGET_NAMES, VIEW_CODES
from ml.data.splitting.grouped import assign_grouped_splits


def _resolve_registry_entries(
    data_root: Path | None = None,
    registry_path: Path | None = None,
) -> list[DatasetRegistryEntry]:
    if registry_path is not None:
        return iter_enabled_registry_entries(load_registry_entries(registry_path))
    if data_root is None:
        raise ValueError("Either data_root or registry_path is required.")
    return [build_default_registry_entry(data_root)]


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _apply_proposed_splits(records: list[CanonicalDatasetRecord]) -> dict[str, str]:
    group_ids = {f"{record.dataset_id}::{record.split_group}" for record in records}
    assignments = assign_grouped_splits(group_ids)
    return {record.sample_id: assignments[f"{record.dataset_id}::{record.split_group}"] for record in records}


def _legacy_row_from_record(record: CanonicalDatasetRecord, proposed_split: str) -> dict[str, Any]:
    primary_image = record.images[0] if record.images else {}
    primary_descriptor = record.image_descriptors[0] if record.image_descriptors else {}
    provenance = record.provenance
    questionnaire = record.questionnaire
    image_file_name = (
        str(primary_image.get("member_name"))
        if primary_image.get("member_name")
        else str(primary_image.get("local_path", f"{record.sample_id}.jpg"))
    )
    view_code = str(primary_descriptor.get("capture_view") or provenance.get("view_code") or "")

    return {
        "dataset_id": record.dataset_id,
        "sample_id": record.sample_id,
        "image_file_name": image_file_name,
        "image_stem": record.sample_id,
        "group_id": record.patient_id,
        "site_id": record.site_id,
        "capture_timestamp": primary_descriptor.get("captured_at") or "",
        "capture_position": primary_descriptor.get("capture_position") or "",
        "view_code": view_code,
        "view_name": VIEW_CODES.get(view_code, "unknown"),
        "primary_image_zip": primary_image.get("archive_path", ""),
        "primary_label_zip": provenance.get("primary_label_zip", ""),
        "split_source_original": ((provenance.get("source_splits") or [""])[0] if provenance.get("source_splits") else ""),
        "source_splits": _json_dumps(provenance.get("source_splits", [])),
        "archive_memberships": _json_dumps(provenance.get("archive_memberships", [])),
        "archive_memberships_english": _json_dumps(provenance.get("archive_memberships_english", [])),
        "raw_targets": _json_dumps(provenance.get("raw_targets", {})),
        "metadata_json": _json_dumps(questionnaire),
        "gender": questionnaire.get("gender", ""),
        "age_band": questionnaire.get("age", questionnaire.get("age_band", "")),
        "location_code": questionnaire.get("location", record.site_id),
        "questionnaire_answers": _json_dumps(questionnaire),
        **record.labels,
        "proposed_split": proposed_split,
    }


def build_canonical_manifest(
    data_root: Path | None = None,
    registry_path: Path | None = None,
) -> tuple[list[CanonicalDatasetRecord], dict[str, Any]]:
    registry_entries = _resolve_registry_entries(data_root=data_root, registry_path=registry_path)
    records: list[CanonicalDatasetRecord] = []
    dataset_summaries: dict[str, Any] = {}

    for entry in registry_entries:
        adapter = instantiate_adapter(entry)
        dataset_records, dataset_summary = adapter.build_records()
        records.extend(dataset_records)
        dataset_summaries[entry.dataset_id] = dataset_summary

    split_assignments = _apply_proposed_splits(records)
    summary: dict[str, Any] = {
        "datasets": dataset_summaries,
        "rows": len(records),
        "canonical_records": len(records),
        "unique_groups": len({f"{record.dataset_id}::{record.split_group}" for record in records}),
        "label_conflicts": [
            item
            for dataset_summary in dataset_summaries.values()
            for item in dataset_summary.get("label_conflicts", [])
        ],
        "missing_image_archives": [
            item
            for dataset_summary in dataset_summaries.values()
            for item in dataset_summary.get("missing_image_archives", [])
        ],
        "target_distribution": {
            target_name: dict(
                Counter(
                    record.labels[target_name]
                    for record in records
                    if record.label_mask.get(target_name, False)
                )
            )
            for target_name in TARGET_NAMES
        },
        "dataset_distribution": dict(Counter(record.dataset_id for record in records)),
        "proposed_split_distribution": dict(Counter(split_assignments[record.sample_id] for record in records)),
    }
    summary["label_conflict_count"] = len(summary["label_conflicts"])
    return records, summary


def build_manifest(
    data_root: Path | None = None,
    registry_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records, summary = build_canonical_manifest(data_root=data_root, registry_path=registry_path)
    split_assignments = _apply_proposed_splits(records)
    rows = [_legacy_row_from_record(record, split_assignments[record.sample_id]) for record in records]
    return rows, summary


def write_manifest_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        output_path.write_text("", encoding="utf-8")
        return

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_canonical_manifest_jsonl(records: list[CanonicalDatasetRecord], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    split_assignments = _apply_proposed_splits(records)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            payload = {
                **record.to_dict(),
                "assigned_split": split_assignments.get(record.sample_id, "train"),
            }
            handle.write(json.dumps(payload, ensure_ascii=False))
            handle.write("\n")


def write_summary_json(summary: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
