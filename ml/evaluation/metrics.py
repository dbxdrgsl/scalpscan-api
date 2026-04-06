from __future__ import annotations

from collections import defaultdict


def compute_head_metrics(predictions: dict[str, list[int]], targets: dict[str, list[int]]) -> dict[str, dict[str, float]]:
    metrics: dict[str, dict[str, float]] = {}
    for target_name, predicted_values in predictions.items():
        expected_values = targets[target_name]
        total = max(len(expected_values), 1)
        exact = sum(int(pred == exp) for pred, exp in zip(predicted_values, expected_values))
        mae = sum(abs(pred - exp) for pred, exp in zip(predicted_values, expected_values)) / total
        metrics[target_name] = {
            "accuracy": exact / total,
            "mae": mae,
        }
    return metrics


def average_metrics(metrics: dict[str, dict[str, float]]) -> dict[str, float]:
    accumulator = defaultdict(float)
    total = max(len(metrics), 1)
    for values in metrics.values():
        for key, value in values.items():
            accumulator[key] += value
    return {key: value / total for key, value in accumulator.items()}
