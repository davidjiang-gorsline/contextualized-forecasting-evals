"""A made-up series (trend + seasonal wave) with a short text note every 12 steps. Runs offline."""

import math
from dataclasses import dataclass

import pandas as pd

from cfevals.benchmarks.base import Benchmark, Series


@dataclass(kw_only=True)
class Synthetic(Benchmark):
    frequency: str
    start: str
    periods: int
    seasonal_period: int
    horizon: int
    min_history: int
    max_history: int | None = None

    def load(self) -> list[Series]:
        times = pd.date_range(self.start, periods=self.periods, freq=self.frequency).to_pydatetime().tolist()
        values, covariate, context = [], [], []
        for i, time in enumerate(times):
            seasonal = math.sin(2 * math.pi * i / self.seasonal_period)
            slow_wave = math.cos(math.pi * i / self.seasonal_period)
            values.append(50 + 0.05 * i + 2.5 * seasonal + 0.5 * slow_wave)
            covariate.append(seasonal)
            if i % 12 == 0:
                phase = "rising" if seasonal >= 0 else "cooling"
                context.append((time, f"Cycle signal is {phase}; long-run regime remains uptrend at step {i}."))
        return [
            Series(
                id=f"synthetic-{self.frequency}",
                times=times,
                values=values,
                context=context,
                features={"known_covariate": covariate},
                seasonal_period=self.seasonal_period,
                horizon=self.horizon,
                min_history=self.min_history,
                max_history=self.max_history,
            )
        ]
