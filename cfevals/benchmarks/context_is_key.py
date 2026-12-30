"""Context Is Key (CiK): short series that can only be forecast well by reading the text.

Each series has a single cutoff, fixed by the dataset, and the text is what is known at that moment.
https://huggingface.co/datasets/ServiceNow/context-is-key (downloaded once, then cached).
"""

import json
import os
from collections.abc import Iterator
from datetime import datetime
from fractions import Fraction
from functools import partial

import numpy as np
import pandas as pd

from cfevals.benchmarks.base import Benchmark, Series
from cfevals.metrics import crps


class ContextIsKey(Benchmark):
    fixed_cutoff = True

    def load(self) -> Iterator[Series]:
        from datasets import load_dataset  # slow import, so only when this benchmark runs

        rows = load_dataset("ServiceNow/context-is-key", split="test", cache_dir=os.environ.get("CFEVALS_CACHE"))
        for row in rows:
            past, future = _read_values(row["past_time"]), _read_values(row["future_time"])
            cutoff = past[-1][0]
            times, values = zip(*past, *future)
            yield Series(
                id=f"{row['name']}-{row['seed']}",
                times=list(times),
                values=list(values),
                context=[
                    (cutoff, f"{field.capitalize()}: {row[field]}")
                    for field in ("background", "scenario", "constraints")
                    if row[field]
                ],
                horizon=len(future),
                min_history=len(past),
                seasonal_period=max(row["seasonal_period"], 1),
                weight=float(Fraction(row["weight"])),
                extra_scores=partial(rcrps, row),
            )


def rcrps(row: dict, actual: np.ndarray, samples: np.ndarray) -> dict[str, float]:
    """The benchmark's official score, following scripts/compute_rcrps_with_hf_dataset.py in
    https://github.com/ServiceNow/context-is-key-forecasting.

    It is CRPS with half the weight on the region of interest, plus a penalty for forecasts that
    break the task's constraints, scaled so tasks are comparable, and capped at 5.
    """
    per_step = crps(actual, samples)
    region = row["region_of_interest"]
    if region:
        error = 0.5 * per_step[region].mean() + 0.5 * np.delete(per_step, region).mean()
    else:
        error = per_step.mean()

    # How far each sample strays outside the allowed range, averaged over the steps.
    excess = (row["constraint_min"] - samples).clip(min=0).mean(axis=1)
    excess += (samples - row["constraint_max"]).clip(min=0).mean(axis=1)
    limited_steps = row["constraint_variable_max_index"]
    if limited_steps:
        limits = np.array(row["constraint_variable_max_values"])
        excess += (samples[:, limited_steps] - limits).clip(min=0).mean(axis=1)
    penalty = 10 * crps(np.zeros(1), excess[:, None])[0]

    return {"rcrps": min(float(row["metric_scaling"] * (error + penalty)), 5.0)}


def _read_values(text: str) -> list[tuple[datetime, float]]:
    """Parse '{"column": {"timestamp": value, ...}}'. The dataset always has exactly one column.

    Monthly series give only "2023-11", which pandas reads as the first of the month.
    """
    (column,) = json.loads(text).values()
    return [(pd.Timestamp(time).to_pydatetime(), float(value)) for time, value in column.items() if value is not None]
