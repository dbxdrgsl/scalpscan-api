from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any
from zipfile import ZipFile

from ml.data.datasets.base import CanonicalDatasetRecord, DatasetAdapter
from ml.data.manifest.constants import (
    TARGET_DEFINITIONS,
    TARGET_NAMES,
    VIEW_CODES,
    archive_suffix_to_english,
    extract_capture_position,
    extract_capture_timestamp,
    extract_image_stem,
    extract_subject_key,
    extract_view_code,
    normalize_archive_stem,
)
from ml.data.metadata.indexer import build_metadata_index


def _zip_kind(path: Path) -> str:
    with ZipFile(path) as zf:
        names = zf.namelist()
    has_json = any(name.lower().endswith(".json") for name in names)
    has_jpg = any(name.lower().endswith(".jpg") for name in names)
    if has_json and not has_jpg:
        return "label"
    if has_jpg and not has_json:
        return "image"
    return "other"


def _collect_split_archives(split_dir: Path) -> tuple[dict[str, Path], dict[str, Path], Counter]:
    label_zips: dict[str, Path] = {}
    image_zips: dict[str, Path] = {}
    stats = Counter()

    for path in sorted(split_dir.glob("*.zip")):
        suffix = normalize_archive_stem(path)
        kind = _zip_kind(path)
        if kind == "label":
            if suffix in label_zips:
                stats["duplicate_label_archives"] += 1
                continue
            label_zips[suffix] = path
            stats["label_archives"] += 1
        elif kind == "image":
            if suffix in image_zips:
                stats["duplicate_image_archives"] += 1
                continue
            image_zips[suffix] = path
            stats["image_archives"] += 1
        else:
            stats["other_archives"] += 1

    return label_zips, image_zips, stats


class ScalpKoreanDatasetAdapter(DatasetAdapter):
    def build_records(self) -> tuple[list[CanonicalDatasetRecord], dict[str, Any]]:
        data_root = Path(self.entry.data_path)
        metadata_index = build_metadata_index(data_root)
        rows: dict[str, dict[str, Any]] = {}
        summary: dict[str, Any] = {
            "dataset_id": self.entry.dataset_id,
            "dataset_version": self.entry.dataset_version,
            "data_root": str(data_root),
            "label_conflicts": [],
            "missing_image_archives": [],
            "split_stats": {},
        }

        for raw_split in ("Training", "Validation"):
            split_dir = data_root / raw_split
            label_zips, image_zips, split_stats = _collect_split_archives(split_dir)
            summary["split_stats"][raw_split] = dict(split_stats)

            for suffix, label_zip in label_zips.items():
                image_zip = image_zips.get(suffix)
                if image_zip is None:
                    summary["missing_image_archives"].append(
                        {
                            "split": raw_split,
                            "label_zip": str(label_zip),
                            "normalized_suffix": suffix,
                        }
                    )
                    continue

                english_suffix = archive_suffix_to_english(suffix)
                with ZipFile(label_zip) as zf:
                    for member in zf.namelist():
                        if not member.lower().endswith(".json"):
                            continue

                        payload = json.loads(zf.read(member).decode("utf-8-sig"))
                        image_name = str(payload["image_file_name"])
                        image_stem = extract_image_stem(image_name)
                        labels = {target.english_name: int(payload[target.raw_field]) for target in TARGET_DEFINITIONS}
                        raw_targets = {target.raw_field: int(payload[target.raw_field]) for target in TARGET_DEFINITIONS}
                        metadata = metadata_index.get(image_stem, {})
                        view_code = extract_view_code(image_name)

                        record = rows.get(image_name)
                        if record is None:
                            rows[image_name] = {
                                "sample_id": image_stem,
                                "patient_id": extract_subject_key(image_name),
                                "site_id": metadata.get("location", view_code) or view_code or "scalp",
                                "images": [
                                    {
                                        "archive_path": str(image_zip),
                                        "member_name": image_name,
                                        "modality": "macro",
                                        "dataset_split": raw_split.lower(),
                                    }
                                ],
                                "image_descriptors": [
                                    {
                                        "capture_view": view_code or None,
                                        "view_name": VIEW_CODES.get(view_code, "unknown"),
                                        "modality": "macro",
                                        "captured_at": extract_capture_timestamp(image_name) or None,
                                        "capture_position": extract_capture_position(image_name) or None,
                                        "body_site": "scalp",
                                        "site_id": metadata.get("location", view_code) or view_code or "scalp",
                                    }
                                ],
                                "labels": labels,
                                "label_mask": {name: True for name in TARGET_NAMES},
                                "questionnaire": metadata,
                                "symptoms": {},
                                "longitudinal": {},
                                "clinician_annotations": {},
                                "provenance": {
                                    "source_splits": {raw_split.lower()},
                                    "archive_memberships": {suffix},
                                    "archive_memberships_english": {english_suffix},
                                    "primary_image_zip": str(image_zip),
                                    "primary_label_zip": str(label_zip),
                                    "raw_targets": raw_targets,
                                    "image_file_name": image_name,
                                    "view_code": view_code,
                                },
                                "split_group": extract_subject_key(image_name),
                            }
                            continue

                        if record["labels"] != labels:
                            summary["label_conflicts"].append(
                                {
                                    "image_file_name": image_name,
                                    "existing": record["labels"],
                                    "incoming": labels,
                                    "label_zip": str(label_zip),
                                }
                            )
                            continue

                        record["provenance"]["source_splits"].add(raw_split.lower())
                        record["provenance"]["archive_memberships"].add(suffix)
                        record["provenance"]["archive_memberships_english"].add(english_suffix)

        records = [
            CanonicalDatasetRecord(
                dataset_id=self.entry.dataset_id,
                sample_id=payload["sample_id"],
                patient_id=payload["patient_id"],
                site_id=payload["site_id"],
                images=payload["images"],
                image_descriptors=payload["image_descriptors"],
                labels=payload["labels"],
                label_mask=payload["label_mask"],
                questionnaire=payload["questionnaire"],
                symptoms=payload["symptoms"],
                longitudinal=payload["longitudinal"],
                clinician_annotations=payload["clinician_annotations"],
                provenance={
                    **payload["provenance"],
                    "source_splits": sorted(payload["provenance"]["source_splits"]),
                    "archive_memberships": sorted(payload["provenance"]["archive_memberships"]),
                    "archive_memberships_english": sorted(payload["provenance"]["archive_memberships_english"]),
                },
                split_group=payload["split_group"],
            )
            for payload in sorted(rows.values(), key=lambda item: item["sample_id"])
        ]

        summary["record_count"] = len(records)
        summary["unique_patients"] = len({record.patient_id for record in records})
        summary["label_conflict_count"] = len(summary["label_conflicts"])
        summary["target_distribution"] = {
            target_name: dict(Counter(record.labels[target_name] for record in records)) for target_name in TARGET_NAMES
        }
        return records, summary
