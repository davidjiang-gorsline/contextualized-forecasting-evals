"""Context Is Key (CiK): short series that can only be forecast well by reading the text.

https://huggingface.co/datasets/ServiceNow/context-is-key (downloaded once, then cached).
"""

import json
import os
from collections.abc import Iterator

from cfevals.task import Task


def load() -> Iterator[Task]:
    from datasets import load_dataset  # slow import, so only when this benchmark runs

    rows = load_dataset("ServiceNow/context-is-key", split="test", cache_dir=os.environ.get("CFEVALS_CACHE"))
    for i, row in enumerate(rows):
        yield Task(
            id=f"{row['name']}-{row['seed']}-{i}",
            history=_series(row["past_time"]),
            future=_series(row["future_time"]),
            context=[
                f"{field.capitalize()}: {row[field]}"
                for field in ("background", "scenario", "constraints")
                if row[field]
            ],
            seasonal_period=max(row["seasonal_period"], 1),
        )


def _series(text: str) -> list[float]:
    """Parse '{"column": {"timestamp": value, ...}}'. The dataset always has exactly one column."""
    (column,) = json.loads(text).values()
    return [float(value) for value in column.values() if value is not None]
