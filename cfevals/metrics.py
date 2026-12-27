"""Scores for one forecast against what actually happened. Lower is better for all of them."""

import numpy as np

from cfevals.task import Forecast, Task


def score(task: Task, forecast: Forecast) -> dict[str, float]:
    actual = np.array(task.future)
    point = np.array(forecast.point, dtype=float)
    samples = np.array(forecast.samples or [forecast.point], dtype=float)
    horizon = len(actual)
    if point.shape != (horizon,) or samples.shape != (len(samples), horizon):
        raise ValueError(f"{task.id}: expected {horizon} steps, got point {point.shape}, samples {samples.shape}")
    if not (np.isfinite(point).all() and np.isfinite(samples).all()):
        raise ValueError(f"{task.id}: forecast contains NaN or infinity")

    error = np.abs(actual - point)
    size = (np.abs(actual) + np.abs(point)) / 2
    return {
        "mae": float(error.mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "smape": float((error / np.where(size == 0, 1, size)).mean()),
        "mase": float(error.mean() / _typical_seasonal_change(task)),
        "crps": _crps(samples, actual),
    }


def _typical_seasonal_change(task: Task) -> float:
    """Average change in the history from one season to the next, the yardstick for MASE."""
    history = np.array(task.history)
    lag = task.seasonal_period if len(history) > task.seasonal_period else 1
    changes = np.abs(history[lag:] - history[:-lag])
    return float(changes.mean()) if changes.any() else 1.0


def _crps(samples: np.ndarray, actual: np.ndarray) -> float:
    """Rewards samples close to the truth and honest about their spread. Equals MAE for a single sample."""
    distance = np.abs(samples - actual).mean()
    spread = np.abs(samples[:, None] - samples[None, :]).mean()
    return float(distance - spread / 2)
