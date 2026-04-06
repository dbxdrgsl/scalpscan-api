from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZipFile


def build_metadata_index(data_root: Path) -> dict[str, dict[str, str]]:
    meta_dir = data_root / "Meta"
    meta_zip = next(meta_dir.glob("*.zip"), None)
    if meta_zip is None:
        return {}

    metadata: dict[str, dict[str, str]] = {}
    with ZipFile(meta_zip) as zf:
        for name in zf.namelist():
            if not name.lower().endswith(".json"):
                continue
            stem = Path(name).stem.replace("_META", "")
            payload = json.loads(zf.read(name).decode("utf-8-sig"))
            metadata[stem] = payload

    return metadata
