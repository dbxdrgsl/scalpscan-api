from __future__ import annotations

import hashlib
from typing import Iterable


def assign_grouped_splits(
    group_ids: Iterable[str],
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
) -> dict[str, str]:
    if train_ratio <= 0 or validation_ratio < 0 or train_ratio + validation_ratio >= 1:
        raise ValueError("Invalid split ratios.")

    assignments: dict[str, str] = {}
    for group_id in group_ids:
        digest = hashlib.md5(group_id.encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) / 0xFFFFFFFF
        if bucket < train_ratio:
            assignments[group_id] = "train"
        elif bucket < train_ratio + validation_ratio:
            assignments[group_id] = "validation"
        else:
            assignments[group_id] = "test"
    return assignments
