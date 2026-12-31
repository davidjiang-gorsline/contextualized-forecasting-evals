"""The template every model follows, the Past it receives and the Forecast it returns."""

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime

import numpy as np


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
    """The template for a model: what is known now goes in, a forecast comes out.

    Loading weights or opening an API client goes in the constructor, which takes an optional `version`
    if the model has several. Import heavy packages there too, so other models run without them.
    """

    version: str | None = None  # set it in the constructor if there are several; saved with the results

    @abstractmethod
    def predict(self, past: Past) -> Forecast:
        """Forecast one value for each of `past.future_times`.

        Called once per cutoff. A model that needs training fits on `past` in here.
        """


def api_key(name: str) -> str:
    key = os.environ.get(name)
    if not key:
        raise ValueError(f"{name} is not set. Add it to .env in the repo folder (see .env.example).")
    return key
