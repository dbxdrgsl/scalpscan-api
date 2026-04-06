from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from ml.data.manifest.builder import build_manifest


class ManifestBuilderTests(unittest.TestCase):
    def test_builder_deduplicates_archives_and_merges_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "Meta").mkdir()
            (root / "Training").mkdir()
            (root / "Validation").mkdir()

            image_name = "0001_SUBJECT01_1700000000000_2_TH.jpg"
            stem = "0001_SUBJECT01_1700000000000_2_TH"

            with ZipFile(root / "Meta" / "META_DATA.zip", "w") as zf:
                zf.writestr(
                    f"{stem}_META.json",
                    json.dumps({"gender": "여", "age": "20대", "location": "TH", "answers1": "1일 1회"}),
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

            with ZipFile(root / "Training" / "[라벨]비듬_1.경증.zip", "w") as zf:
                zf.writestr(f"{stem}.json", json.dumps(label_payload))
            with ZipFile(root / "Training" / "[라벨]비듬_1.경증(1).zip", "w") as zf:
                zf.writestr(f"{stem}.json", json.dumps(label_payload))
            with ZipFile(root / "Training" / "[원천]비듬_1.zip", "w") as zf:
                zf.writestr(image_name, b"fake-image")
            with ZipFile(root / "Training" / "[라벨]피지과다_2.중등도.zip", "w") as zf:
                zf.writestr(f"{stem}.json", json.dumps(label_payload))
            with ZipFile(root / "Training" / "[원천]피지과다_2.중등도.zip", "w") as zf:
                zf.writestr(image_name, b"fake-image")

            rows, summary = build_manifest(root)

            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["micro_flaking"], 1)
            self.assertEqual(row["excess_sebum"], 2)
            self.assertEqual(row["gender"], "여")
            self.assertEqual(row["age_band"], "20대")
            self.assertIn("비듬_1.경증", row["archive_memberships"])
            self.assertIn("피지과다_2.중등도", row["archive_memberships"])
            self.assertEqual(summary["label_conflict_count"], 0)


if __name__ == "__main__":
    unittest.main()
