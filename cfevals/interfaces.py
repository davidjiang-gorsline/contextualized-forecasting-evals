"""What benchmarks, models and the engine hand to each other.

    benchmark --Series--> engine --Past--> model --Forecast--> engine

A model only ever receives a Past, which the engine cuts from a Series at the cutoff date.
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from itertools import pairwise

import numpy as np


@dataclass
class Series:
    """One dated series from a benchmark, complete with the values to be forecast.

    Every date means "known from this moment on". That is the one thing the harness cannot check:
    a text dated earlier than it was really available would leak.
    """

    id: str
    times: list[datetime]  # oldest first, no repeats
    values: list[float]
    context: list[tuple[datetime, str]]  # dated text, in any order
    horizon: int  # steps to forecast from each cutoff
    min_history: int  # values available at the first cutoff
    max_history: int | None = None  # drop values older than this many steps
    features: dict[str, list[float]] = field(default_factory=dict)  # extra numbers, one per value
    seasonal_period: int = 1  # used only to scale the MASE score
    weight: float = 1.0  # how much this series counts in the average scores
    extra_scores: Callable[[np.ndarray, np.ndarray], dict[str, float]] | None = None  # (actual, samples) -> scores

    def __post_init__(self):
        for name, numbers in {"values": self.values, **self.features}.items():
            if len(numbers) != len(self.times):
                raise ValueError(f"{self.id}: {len(self.times)} times but {len(numbers)} {name}")
            if not all(map(math.isfinite, numbers)):
                raise ValueError(f"{self.id}: {name} contains NaN or infinity")
        for earlier, later in pairwise(self.times):
            if later <= earlier:
                raise ValueError(f"{self.id}: times must be in order without repeats, but {later} follows {earlier}")


@dataclass
class Past:
    """Everything a model may know at the cutoff. The cutoff is the last entry of `times`."""

    times: list[datetime]
    values: list[float]
    context: list[tuple[datetime, str]]  # oldest first
    features: dict[str, list[float]]
    future_times: list[datetime]  # the dates to forecast, without their values

    @property
    def horizon(self) -> int:
        return len(self.future_times)


@dataclass
class Forecast:
    point: list[float]  # one value per future date
    samples: list[list[float]] | None = None  # possible futures, each as long as `point`
    justification: str | None = None

    @classmethod
    def from_quantiles(cls, point, levels: list[float], quantiles, justification=None) -> "Forecast":
        """Build from one row of values per quantile level, by reading off 100 evenly spaced levels."""
        order = np.argsort(levels)
        levels = np.array(levels, dtype=float)[order]
        quantiles = np.array(quantiles, dtype=float)[order]
        even_levels = (np.arange(100) + 0.5) / 100
        samples = np.array([np.interp(even_levels, levels, step) for step in quantiles.T]).T
        return cls([float(value) for value in point], samples.tolist(), justification)


class Model(ABC):
    """Every model subclasses this. One that needs training fits on `past` inside `predict`."""

    @abstractmethod
    def predict(self, past: Past) -> Forecast: ...
