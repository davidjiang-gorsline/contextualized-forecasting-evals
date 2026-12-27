"""The two data shapes everything else passes around, plus the no-leakage window splitter."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Task:
    """One question for a model: given this history and context, what comes next?"""

    id: str
    history: list[float]
    future: list[float]  # the answer: used for scoring, never passed to the model
    context: list[str]  # text known at forecast time, oldest first
    features: dict[str, list[float]] = field(default_factory=dict)  # extra series aligned with history
    seasonal_period: int = 1  # used only to scale MASE


@dataclass
class Forecast:
    point: list[float]  # one value per future step
    samples: list[list[float]] | None = None  # optional alternative paths, each as long as `point`
    justification: str | None = None


def walk_forward(
    times: list[datetime],
    values: list[float],
    features: dict[str, list[float]],
    context: list[tuple[datetime, str]],
    *,
    seasonal_period: int,
    horizon: int,
    min_history: int,
    max_history: int | None = None,
    step: int = 1,
) -> Iterator[Task]:
    """Slide a cutoff through one long series, yielding a Task at each stop.

    Each Task sees only values, features and context dated at or before its cutoff.
    `times` must be in ascending order.
    """
    context = sorted(context)
    for end in range(min_history, len(values) - horizon + 1, step):
        start = max(0, end - max_history) if max_history else 0
        cutoff = times[end - 1]
        yield Task(
            id=cutoff.isoformat(),
            history=values[start:end],
            future=values[end : end + horizon],
            context=[f"[{time.isoformat()}] {text}" for time, text in context if time <= cutoff],
            features={name: series[start:end] for name, series in features.items()},
            seasonal_period=seasonal_period,
        )
