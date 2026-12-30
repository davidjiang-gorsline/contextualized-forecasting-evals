"""The walk-forward engine. All cutting of data by date happens here, for every benchmark and model.

    benchmark --Series--> engine --Past--> model --Forecast--> engine

Benchmarks and models never import each other. This is where they meet.
"""

import json
from collections.abc import Iterator
from dataclasses import replace
from itertools import islice
from pathlib import Path

import numpy as np

from cfevals.benchmarks.base import Benchmark, Series
from cfevals.metrics import score
from cfevals.models.base import Forecast, Model, Past


def walk_forward(series: Series, step: int = 1) -> Iterator[tuple[Past, list[float]]]:
    """Move the cutoff forward `step` values at a time, yielding what is known and what really came next."""
    context = sorted(series.context)
    for end in range(series.min_history, len(series.values) - series.horizon + 1, step):
        start = max(0, end - series.max_history) if series.max_history else 0
        cutoff = series.times[end - 1]
        past = Past(
            times=series.times[start:end],
            values=series.values[start:end],
            context=[(time, text) for time, text in context if time <= cutoff],
            features={name: numbers[start:end] for name, numbers in series.features.items()},
            future_times=series.times[end : end + series.horizon],
        )
        if not past.context:
            raise ValueError(f"{series.id}: no context is available yet at {cutoff}")
        yield past, series.values[end : end + series.horizon]


def run(
    benchmark: Benchmark, model: Model, output_dir: Path, step: int = 1, limit: int | None = None, **settings: int
) -> dict:
    """Score `model` at every cutoff. Writes forecasts.jsonl as it goes and results.json at the end.

    `settings` replace the benchmark's own horizon, min_history or max_history.
    """
    for given, template in ((benchmark, Benchmark), (model, Model)):
        if not isinstance(given, template):
            raise TypeError(f"{given!r} must be an instance of a {template.__name__} subclass")
    output_dir.mkdir(parents=True, exist_ok=True)
    scores, weights = [], []
    all_series = (replace(series, **settings) for series in benchmark.load())
    windows = ((series, *window) for series in all_series for window in walk_forward(series, step))
    with open(output_dir / "forecasts.jsonl", "w") as log:
        for series, past, actual in islice(windows, limit):
            # Read these before the model runs, so that nothing it does to `past` can affect them.
            record = {
                "series": series.id,
                "cutoff": past.times[-1].isoformat(),
                "history_count": len(past.values),
                "context_count": len(past.context),
                "latest_context": past.context[-1][0].isoformat(),
            }
            history = list(past.values)
            forecast = model.predict(past)
            scores.append(_score(series, history, actual, forecast))
            weights.append(series.weight)
            record |= {
                "forecast": forecast.point,
                "actual": actual,
                "metrics": scores[-1],
                "justification": forecast.justification,
            }
            log.write(json.dumps(record) + "\n")
            log.flush()
    if not scores:
        raise ValueError("Nothing to forecast: every series is shorter than min_history + horizon")

    metrics = {
        name: sum(weight * s[name] for weight, s in zip(weights, scores)) / sum(weights) for name in scores[0]
    }
    results = {
        "benchmark": {"class": type(benchmark).__name__, **vars(benchmark), **settings},
        "model": {"class": type(model).__name__, "version": model.version},
        "step": step,
        "limit": limit,
        "num_forecasts": len(scores),
        "metrics": metrics,
    }
    (output_dir / "results.json").write_text(json.dumps(results, indent=2, default=str))
    return results


def _score(series: Series, history: list[float], actual: list[float], forecast: Forecast) -> dict[str, float]:
    """Refuse a malformed forecast, then add the benchmark's own scores to the standard ones."""
    actual = np.array(actual)
    point = np.array(forecast.point, dtype=float)
    samples = np.array(forecast.samples or [forecast.point], dtype=float)
    horizon = len(actual)
    if point.shape != (horizon,) or samples.shape != (len(samples), horizon):
        raise ValueError(f"{series.id}: expected {horizon} steps, got point {point.shape}, samples {samples.shape}")
    if not (np.isfinite(point).all() and np.isfinite(samples).all()):
        raise ValueError(f"{series.id}: forecast contains NaN or infinity")

    scores = score(actual, point, samples, np.array(history), series.seasonal_period)
    if series.extra_scores:
        scores |= series.extra_scores(actual, samples)
    return scores
