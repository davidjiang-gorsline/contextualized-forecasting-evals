"""Scores for one forecast against what actually happened. Lower is better for all of them.

Plain maths on arrays, so it knows nothing about benchmarks or models.
"""

import numpy as np


def score(
    actual: np.ndarray, point: np.ndarray, samples: np.ndarray, history: np.ndarray, seasonal_period: int
) -> dict[str, float]:
    error = np.abs(actual - point)
    size = (np.abs(actual) + np.abs(point)) / 2
    return {
        "mae": float(error.mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "smape": float((error / np.where(size == 0, 1, size)).mean()),
        "mase": float(error.mean() / _typical_seasonal_change(history, seasonal_period)),
        "crps": float(crps(actual, samples).mean()),
    }


def crps(actual: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """One score per step. Rewards samples that are close to the truth and honest about their spread.

    With a single sample this is the absolute error.
    """
    count = len(samples)
    distance = np.abs(samples - actual).mean(axis=0)
    if count == 1:
        return distance
    spread = np.abs(samples[:, None] - samples[None, :]).sum(axis=(0, 1)) / (count * (count - 1))
    return distance - spread / 2


def _typical_seasonal_change(history: np.ndarray, seasonal_period: int) -> float:
    """Average change in the history from one season to the next, the yardstick for MASE."""
    lag = seasonal_period if len(history) > seasonal_period else 1
    changes = np.abs(history[lag:] - history[:-lag])
    return float(changes.mean()) if changes.any() else 1.0
