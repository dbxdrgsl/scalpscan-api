from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from ml.data.manifest.builder import build_canonical_manifest, build_manifest, write_canonical_manifest_jsonl


class DatasetRegistryTests(unittest.TestCase):
    def test_registry_supports_korean_and_synthetic_datasets(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            scalp_root = root / "scalp_ko"
            synthetic_path = root / "synthetic.jsonl"
            registry_path = root / "registry.json"
            canonical_output = root / "canonical_manifest.jsonl"

            (scalp_root / "Meta").mkdir(parents=True)
            (scalp_root / "Training").mkdir()
            (scalp_root / "Validation").mkdir()

            image_name = "0001_SUBJECT01_1700000000000_2_TH.jpg"
            stem = "0001_SUBJECT01_1700000000000_2_TH"

            with ZipFile(scalp_root / "Meta" / "META_DATA.zip", "w") as zf:
                zf.writestr(
                    f"{stem}_META.json",
                    json.dumps({"gender": "여", "age": "20대", "location": "TH"}),
                )

            label_payload = {
                "image_id": "0001_SUBJECT01_1700000000000_2",
                "image_file_name": image_name,
                "value_1": "1",
                "value_2": "2",
                "value_3": "0",
                "value_4": "0",
                "value_5": "1",
                "value_6": "0",
            }

            with ZipFile(scalp_root / "Training" / "[라벨]비듬_1.경증.zip", "w") as zf:
                zf.writestr(f"{stem}.json", json.dumps(label_payload))
            with ZipFile(scalp_root / "Training" / "[원천]비듬_1.zip", "w") as zf:
                zf.writestr(image_name, b"fake-image")

            synthetic_record = {
                "sample_id": "synthetic-1",
                "patient_id": "patient-x",
                "site_id": "vertex",
                "images": [{"local_path": str(root / "synthetic.jpg"), "modality": "trichoscopy"}],
                "image_descriptors": [{"modality": "trichoscopy", "capture_view": "TH", "body_site": "scalp"}],
                "labels": {"hair_loss": 2},
                "label_mask": {"hair_loss": True},
                "questionnaire": {"age_band": "30s"},
                "provenance": {"extra_labels": {"norwood_stage": 3}},
                "split_group": "patient-x",
            }
            synthetic_path.write_text(json.dumps(synthetic_record) + "\n", encoding="utf-8")
            (root / "synthetic.jpg").write_bytes(b"fake-image")

            registry_path.write_text(
                json.dumps(
                    {
                        "datasets": [
                            {
                                "dataset_id": "scalp_ko_v1",
                                "adapter_class": "ml.data.datasets.scalp_ko_v1.ScalpKoreanDatasetAdapter",
                                "data_path": str(scalp_root),
                                "enabled": True,
                            },
                            {
                                "dataset_id": "synthetic_ext_v1",
                                "adapter_class": "ml.data.datasets.jsonl_v1.JsonLinesDatasetAdapter",
                                "data_path": str(synthetic_path),
                                "enabled": True,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            records, summary = build_canonical_manifest(registry_path=registry_path)
            rows, _ = build_manifest(registry_path=registry_path)
            rows_again, _ = build_manifest(registry_path=registry_path)
            write_canonical_manifest_jsonl(records, canonical_output)

            self.assertEqual(len(records), 2)
            self.assertEqual(summary["dataset_distribution"]["scalp_ko_v1"], 1)
            self.assertEqual(summary["dataset_distribution"]["synthetic_ext_v1"], 1)
            synthetic = next(record for record in records if record.dataset_id == "synthetic_ext_v1")
            self.assertEqual(synthetic.provenance["extra_labels"]["norwood_stage"], 3)
            self.assertEqual(synthetic.symptoms, {})
            self.assertEqual(synthetic.longitudinal, {})
            self.assertEqual(
                {row["sample_id"]: row["proposed_split"] for row in rows},
                {row["sample_id"]: row["proposed_split"] for row in rows_again},
            )

            payloads = [json.loads(line) for line in canonical_output.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertTrue(all("assigned_split" in payload for payload in payloads))


if __name__ == "__main__":
    unittest.main()
