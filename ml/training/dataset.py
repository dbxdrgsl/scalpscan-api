from __future__ import annotations

import csv
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from ml.data.manifest.constants import TARGET_NAMES


def load_manifest_rows(manifest_path: Path, split: str | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if split and row.get("proposed_split") != split:
                continue
            rows.append(row)
    return rows


def image_to_tensor(image: Image.Image, image_size: int = 224) -> torch.Tensor:
    image = image.convert("RGB").resize((image_size, image_size))
    tensor = torch.from_numpy(np.array(image)).float() / 255.0
    return tensor.permute(2, 0, 1)


class ScalpManifestDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], image_size: int = 224) -> None:
        self.rows = rows
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        row = self.rows[index]
        image_zip_path = Path(row["primary_image_zip"])
        image_name = row["image_file_name"]
        with ZipFile(image_zip_path) as zf:
            image_bytes = zf.read(image_name)
        image = Image.open(BytesIO(image_bytes))
        image_tensor = image_to_tensor(image, image_size=self.image_size)
        targets = {name: torch.tensor(int(row[name]), dtype=torch.long) for name in TARGET_NAMES}
        return image_tensor, targets
