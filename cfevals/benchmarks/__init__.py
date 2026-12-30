"""Every benchmark by name. Each entry is a function that returns the Series to walk through."""

from functools import partial

from cfevals.benchmarks import context_is_key, fnspid, synthetic

BENCHMARKS = {
    "synthetic-hourly": partial(
        synthetic.load, frequency="h", start="2024-01-01", periods=240, seasonal_period=24,
        horizon=6, min_history=48,
    ),
    "synthetic-daily": partial(
        synthetic.load, frequency="D", start="2023-01-01", periods=180, seasonal_period=7,
        horizon=14, min_history=60, max_history=120,
    ),
    "synthetic-weekly": partial(
        synthetic.load, frequency="W", start="2018-01-07", periods=260, seasonal_period=52,
        horizon=8, min_history=104, max_history=208,
    ),
    "synthetic-monthly": partial(
        synthetic.load, frequency="MS", start="2010-01-01", periods=180, seasonal_period=12,
        horizon=12, min_history=60, max_history=120,
    ),
    "fnspid": partial(fnspid.load, symbol="A", horizon=3, min_history=20, max_history=252),
    "cik": context_is_key.load,
}
