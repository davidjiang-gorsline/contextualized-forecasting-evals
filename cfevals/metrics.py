"""Scores for one forecast against what actually happened. Lower is better for all of them."""

import numpy as np

from cfevals.interfaces import Forecast, Series


def score(series: Series, history: list[float], actual: list[float], forecast: Forecast) -> dict[str, float]:
    actual = np.array(actual)
    point = np.array(forecast.point, dtype=float)
    samples = np.array(forecast.samples or [forecast.point], dtype=float)
    horizon = len(actual)
    if point.shape != (horizon,) or samples.shape != (len(samples), horizon):
        raise ValueError(f"{series.id}: expected {horizon} steps, got point {point.shape}, samples {samples.shape}")
    if not (np.isfinite(point).all() and np.isfinite(samples).all()):
        raise ValueError(f"{series.id}: forecast contains NaN or infinity")

    error = np.abs(actual - point)
    size = (np.abs(actual) + np.abs(point)) / 2
    scores = {
        "mae": float(error.mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "smape": float((error / np.where(size == 0, 1, size)).mean()),
        "mase": float(error.mean() / _typical_seasonal_change(history, series.seasonal_period)),
        "crps": float(crps(actual, samples).mean()),
    }
    if series.extra_scores:
        scores |= series.extra_scores(actual, samples)
    return scores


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


def _typical_seasonal_change(history: list[float], seasonal_period: int) -> float:
    """Average change in the history from one season to the next, the yardstick for MASE."""
    history = np.array(history)
    lag = seasonal_period if len(history) > seasonal_period else 1
    changes = np.abs(history[lag:] - history[:-lag])
    return float(changes.mean()) if changes.any() else 1.0
