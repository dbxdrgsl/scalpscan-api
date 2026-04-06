from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.data.manifest.builder import build_manifest, write_manifest_csv, write_summary_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a canonical manifest from the raw ScalpScan dataset.")
    parser.add_argument("--data-root", type=Path, default=Path(os.getenv("SCALPSCAN_DATA_ROOT", r"D:\유형별 두피 이미지")))
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "manifest" / "manifest.csv")
    parser.add_argument("--summary-output", type=Path, default=ROOT / "artifacts" / "manifest" / "summary.json")
    args = parser.parse_args()

    rows, summary = build_manifest(args.data_root)
    write_manifest_csv(rows, args.output)
    write_summary_json(summary, args.summary_output)
    print(f"Manifest rows: {len(rows)}")
    print(f"Manifest written to: {args.output}")
    print(f"Summary written to: {args.summary_output}")


if __name__ == "__main__":
    main()
