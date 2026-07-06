from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.data.manifest.builder import (
    build_canonical_manifest,
    build_manifest,
    write_canonical_manifest_jsonl,
    write_manifest_csv,
    write_summary_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build canonical and legacy manifests from registered datasets.")
    parser.add_argument("--data-root", type=Path, default=Path(os.getenv("SCALPSCAN_DATA_ROOT", r"D:\유형별 두피 이미지")))
    parser.add_argument("--registry", type=Path, default=ROOT / "configs" / "datasets" / "registry.json")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "manifest" / "manifest.csv")
    parser.add_argument(
        "--canonical-output",
        type=Path,
        default=ROOT / "artifacts" / "manifest" / "canonical_manifest.jsonl",
    )
    parser.add_argument("--summary-output", type=Path, default=ROOT / "artifacts" / "manifest" / "summary.json")
    args = parser.parse_args()

    registry_path = args.registry if args.registry.exists() else None
    canonical_records, summary = build_canonical_manifest(data_root=args.data_root, registry_path=registry_path)
    rows, _ = build_manifest(data_root=args.data_root, registry_path=registry_path)

    write_canonical_manifest_jsonl(canonical_records, args.canonical_output)
    write_manifest_csv(rows, args.output)
    write_summary_json(summary, args.summary_output)

    print(f"Canonical records: {len(canonical_records)}")
    print(f"Manifest rows: {len(rows)}")
    print(f"Canonical manifest written to: {args.canonical_output}")
    print(f"Manifest written to: {args.output}")
    print(f"Summary written to: {args.summary_output}")


if __name__ == "__main__":
    main()
