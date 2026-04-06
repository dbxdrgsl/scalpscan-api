from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy a trained artifact into a deployment-ready target directory.")
    parser.add_argument("--source-artifact", type=Path, required=True)
    parser.add_argument("--target-artifact", type=Path, required=True)
    args = parser.parse_args()

    args.target_artifact.mkdir(parents=True, exist_ok=True)
    for filename in ("model.pt", "config.json", "metrics.json", "training.json"):
        source = args.source_artifact / filename
        if source.exists():
            shutil.copy2(source, args.target_artifact / filename)
    print(f"Exported artifact to {args.target_artifact}")


if __name__ == "__main__":
    main()
