from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any
from zipfile import ZipFile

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
from ml.data.splitting.grouped import assign_grouped_splits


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


def build_manifest(data_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    metadata_index = build_metadata_index(data_root)
    manifest_rows: dict[str, dict[str, Any]] = {}
    summary: dict[str, Any] = {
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
                    image_name = payload["image_file_name"]
                    image_stem = extract_image_stem(image_name)
                    labels = {target.english_name: int(payload[target.raw_field]) for target in TARGET_DEFINITIONS}
                    raw_targets = {target.raw_field: int(payload[target.raw_field]) for target in TARGET_DEFINITIONS}
                    metadata = metadata_index.get(image_stem, {})

                    row = manifest_rows.get(image_name)
                    if row is None:
                        view_code = extract_view_code(image_name)
                        manifest_rows[image_name] = {
                            "image_file_name": image_name,
                            "image_stem": image_stem,
                            "group_id": extract_subject_key(image_name),
                            "capture_timestamp": extract_capture_timestamp(image_name),
                            "capture_position": extract_capture_position(image_name),
                            "view_code": view_code,
                            "view_name": VIEW_CODES.get(view_code, "unknown"),
                            "primary_image_zip": str(image_zip),
                            "primary_label_zip": str(label_zip),
                            "split_source_original": raw_split.lower(),
                            "source_splits": {raw_split.lower()},
                            "archive_memberships": {suffix},
                            "archive_memberships_english": {english_suffix},
                            "raw_targets": raw_targets,
                            "metadata_json": metadata,
                            "gender": metadata.get("gender", ""),
                            "age_band": metadata.get("age", ""),
                            "location_code": metadata.get("location", ""),
                            "questionnaire_answers": metadata,
                            **labels,
                        }
                        continue

                    current_labels = {name: row[name] for name in TARGET_NAMES}
                    if current_labels != labels:
                        summary["label_conflicts"].append(
                            {
                                "image_file_name": image_name,
                                "existing": current_labels,
                                "incoming": labels,
                                "label_zip": str(label_zip),
                            }
                        )
                        continue

                    row["source_splits"].add(raw_split.lower())
                    row["archive_memberships"].add(suffix)
                    row["archive_memberships_english"].add(english_suffix)

    assignments = assign_grouped_splits({row["group_id"] for row in manifest_rows.values()})
    final_rows: list[dict[str, Any]] = []
    for row in sorted(manifest_rows.values(), key=lambda item: item["image_file_name"]):
        row["proposed_split"] = assignments[row["group_id"]]
        row["source_splits"] = json.dumps(sorted(row["source_splits"]), ensure_ascii=False)
        row["archive_memberships"] = json.dumps(sorted(row["archive_memberships"]), ensure_ascii=False)
        row["archive_memberships_english"] = json.dumps(sorted(row["archive_memberships_english"]))
        row["raw_targets"] = json.dumps(row["raw_targets"])
        row["metadata_json"] = json.dumps(row["metadata_json"], ensure_ascii=False)
        row["questionnaire_answers"] = json.dumps(row["questionnaire_answers"], ensure_ascii=False)
        final_rows.append(row)

    summary["rows"] = len(final_rows)
    summary["unique_groups"] = len({row["group_id"] for row in final_rows})
    summary["label_conflict_count"] = len(summary["label_conflicts"])
    summary["target_distribution"] = {
        target_name: dict(Counter(row[target_name] for row in final_rows)) for target_name in TARGET_NAMES
    }
    summary["proposed_split_distribution"] = dict(Counter(row["proposed_split"] for row in final_rows))
    return final_rows, summary


def write_manifest_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        output_path.write_text("", encoding="utf-8")
        return

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_summary_json(summary: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
