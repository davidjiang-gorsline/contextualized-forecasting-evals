"""Every benchmark by name. Each entry is an instance of a Benchmark subclass, ready to load."""

from cfevals.benchmarks.context_is_key import ContextIsKey
from cfevals.benchmarks.fnspid import FNSPID
from cfevals.benchmarks.synthetic import Synthetic

BENCHMARKS = {
    "synthetic-hourly": Synthetic(
        frequency="h", start="2024-01-01", periods=240, seasonal_period=24,
        horizon=6, min_history=48,
    ),
    "synthetic-daily": Synthetic(
        frequency="D", start="2023-01-01", periods=180, seasonal_period=7,
        horizon=14, min_history=60, max_history=120,
    ),
    "synthetic-weekly": Synthetic(
        frequency="W", start="2018-01-07", periods=260, seasonal_period=52,
        horizon=8, min_history=104, max_history=208,
    ),
    "synthetic-monthly": Synthetic(
        frequency="MS", start="2010-01-01", periods=180, seasonal_period=12,
        horizon=12, min_history=60, max_history=120,
    ),
    "fnspid": FNSPID(symbol="A", horizon=3, min_history=20, max_history=252),
    "cik": ContextIsKey(),
}
