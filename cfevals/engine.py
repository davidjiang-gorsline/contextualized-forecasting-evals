"""The walk-forward engine. All cutting of data by date happens here, for every benchmark and model."""

import json
from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path

from cfevals.interfaces import Model, Past, Series
from cfevals.metrics import score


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


def run(benchmark: Iterable[Series], model: Model, output_dir: Path, step: int = 1, limit: int | None = None) -> dict:
    """Score `model` at every cutoff. Writes forecasts.jsonl as it goes and results.json at the end."""
    if not isinstance(model, Model):
        raise TypeError(f"{type(model).__name__} must subclass cfevals.interfaces.Model")
    output_dir.mkdir(parents=True, exist_ok=True)
    scores, weights = [], []
    windows = ((series, *window) for series in benchmark for window in walk_forward(series, step))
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
            scores.append(score(series, history, actual, forecast))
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
    results = {"num_forecasts": len(scores), "metrics": metrics}
    (output_dir / "results.json").write_text(json.dumps(results, indent=2))
    return results
