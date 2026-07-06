from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from ml.data.datasets.base import CanonicalDatasetRecord, DatasetAdapter


class JsonLinesDatasetAdapter(DatasetAdapter):
    def build_records(self) -> tuple[list[CanonicalDatasetRecord], dict[str, Any]]:
        path = Path(self.entry.data_path)
        records: list[CanonicalDatasetRecord] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            records.append(CanonicalDatasetRecord.from_payload(payload, dataset_id=self.entry.dataset_id))
        summary: dict[str, Any] = {
            "dataset_id": self.entry.dataset_id,
            "dataset_version": self.entry.dataset_version,
            "record_count": len(records),
            "unique_patients": len({record.patient_id for record in records}),
            "modalities": dict(
                Counter(
                    descriptor.get("modality", "unknown")
                    for record in records
                    for descriptor in record.image_descriptors
                )
            ),
        }
        return records, summary
