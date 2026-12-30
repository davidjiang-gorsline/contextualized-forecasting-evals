"""A made-up series (trend + seasonal wave) with a short text note every 12 steps. Runs offline."""

import math

import pandas as pd

from cfevals.interfaces import Series


def load(*, frequency: str, start: str, periods: int, seasonal_period: int, **windows) -> list[Series]:
    times = pd.date_range(start, periods=periods, freq=frequency).to_pydatetime().tolist()
    values, covariate, context = [], [], []
    for i, time in enumerate(times):
        seasonal = math.sin(2 * math.pi * i / seasonal_period)
        slow_wave = math.cos(math.pi * i / seasonal_period)
        values.append(50 + 0.05 * i + 2.5 * seasonal + 0.5 * slow_wave)
        covariate.append(seasonal)
        if i % 12 == 0:
            phase = "rising" if seasonal >= 0 else "cooling"
            context.append((time, f"Cycle signal is {phase}; long-run regime remains uptrend at step {i}."))
    return [
        Series(
            id=f"synthetic-{frequency}",
            times=times,
            values=values,
            context=context,
            features={"known_covariate": covariate},
            seasonal_period=seasonal_period,
            **windows,
        )
    ]
