"""The template every benchmark follows, and the Series it returns."""

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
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


class Benchmark(ABC):
    """The template for a benchmark: where the data comes from and how it becomes Series.

    Settings such as a stock symbol go in the constructor. Reading and downloading go in `load`.
    """

    fixed_cutoff = False  # True if the dataset sets each cutoff, so walk-forward settings cannot change it

    @abstractmethod
    def load(self) -> Iterable[Series]:
        """Return every series whole, future included. Never split by date here; the engine does that."""
