from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile
import zlib

import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset

from ml.clinical.features import encode_longitudinal_features, encode_structured_features
from ml.clinical.quality import estimate_image_quality
from ml.data.manifest.constants import TARGET_NAMES
from ml.training.dataset import image_to_tensor


def load_canonical_records(manifest_path: Path, split: str | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if split and payload.get("assigned_split") != split:
            continue
        records.append(payload)
    return records


def dataset_sampling_weights(records: list[dict[str, Any]]) -> list[float]:
    dataset_counts: dict[str, int] = {}
    for record in records:
        dataset_counts[record["dataset_id"]] = dataset_counts.get(record["dataset_id"], 0) + 1
    return [1.0 / float(dataset_counts[record["dataset_id"]]) for record in records]


def _read_image_bytes(reference: dict[str, Any]) -> bytes:
    archive_path = reference.get("archive_path")
    member_name = reference.get("member_name")
    local_path = reference.get("local_path")
    if archive_path and member_name:
        with ZipFile(Path(archive_path)) as zf:
            return zf.read(str(member_name))
    if local_path:
        return Path(str(local_path)).read_bytes()
    raise FileNotFoundError("Image reference must include archive_path/member_name or local_path.")


def _derive_review_target(labels: dict[str, int], quality_score: float) -> float:
    if quality_score < 0.35:
        return 1.0
    if labels.get("interfollicular_erythema", 0) >= 3:
        return 1.0
    if labels.get("follicular_pustules", 0) >= 2:
        return 1.0
    if labels.get("hair_loss", 0) >= 3:
        return 1.0
    return 0.0


class ClinicalManifestDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        image_size: int = 224,
        max_images: int = 4,
    ) -> None:
        self.rows = rows
        self.image_size = image_size
        self.max_images = max_images
        self._reported_bad_samples: set[str] = set()

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        last_error: Exception | None = None
        for offset in range(min(16, len(self.rows))):
            row = self.rows[(index + offset) % len(self.rows)]
            try:
                return self._load_row(row)
            except (BadZipFile, FileNotFoundError, KeyError, OSError, UnidentifiedImageError, zlib.error) as exc:
                last_error = exc
                sample_key = f"{row.get('dataset_id')}::{row.get('sample_id')}"
                if sample_key not in self._reported_bad_samples:
                    self._reported_bad_samples.add(sample_key)
                    safe_exc = str(exc).encode("ascii", "backslashreplace").decode("ascii")
                    print(f"Skipping unreadable clinical sample: {sample_key} ({safe_exc})")
        raise RuntimeError("Unable to load a valid clinical sample after multiple attempts.") from last_error

    def _load_row(self, row: dict[str, Any]) -> dict[str, Any]:
        images = torch.zeros((self.max_images, 3, self.image_size, self.image_size), dtype=torch.float32)
        image_mask = torch.zeros((self.max_images,), dtype=torch.bool)
        qualities: list[float] = []

        for image_index, image_ref in enumerate((row.get("images") or [])[: self.max_images]):
            image_bytes = _read_image_bytes(image_ref)
            image = Image.open(BytesIO(image_bytes)).convert("RGB")
            images[image_index] = image_to_tensor(image, image_size=self.image_size)
            image_mask[image_index] = True
            qualities.append(estimate_image_quality(image_bytes).score)

        labels = dict(row.get("labels", {}))
        label_mask = dict(row.get("label_mask", {}))
        quality_target = sum(qualities) / len(qualities) if qualities else 0.0
        return {
            "images": images,
            "image_mask": image_mask,
            "structured_features": torch.tensor(
                encode_structured_features(row.get("questionnaire"), row.get("symptoms")),
                dtype=torch.float32,
            ),
            "longitudinal_features": torch.tensor(
                encode_longitudinal_features(row.get("longitudinal")),
                dtype=torch.float32,
            ),
            "targets": {
                target_name: torch.tensor(int(labels.get(target_name, 0)), dtype=torch.long)
                for target_name in TARGET_NAMES
            },
            "label_mask": {
                target_name: torch.tensor(bool(label_mask.get(target_name, False)), dtype=torch.bool)
                for target_name in TARGET_NAMES
            },
            "quality_target": torch.tensor(quality_target, dtype=torch.float32),
            "review_target": torch.tensor(_derive_review_target(labels, quality_target), dtype=torch.float32),
            "dataset_id": str(row.get("dataset_id", "")),
            "sample_id": str(row.get("sample_id", "")),
        }
