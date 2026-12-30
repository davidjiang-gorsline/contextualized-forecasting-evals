# Guide for coding agents

Read `README.md` first: it explains the whole design.

## Keep it simple
- The aim is a repo that one person can read end to end. Prefer a plain function or a dict to a new layer.
- `Model` and `Benchmark` are the only base classes. Don't add more, or registries, config files
  or options, until something in the repo needs them.

## Boundaries
- `models/` and `benchmarks/` never import each other. Each keeps its base class and data types in its own `base.py`.
- They meet only in `engine.py`, which never names a particular benchmark or model.
- `metrics.py` is plain maths and imports nothing from the repo. A score that belongs to one benchmark lives with it.

## Rules that keep results honest
- Walk-forward validation is the point of the repo. Only `walk_forward` in `engine.py` splits data by date.
  Benchmarks return whole `Series`, and models receive only a `Past`.
- In a `Series`, every date means "known from this moment on".
- Every model subclasses `Model` and implements `predict`. Every benchmark subclasses `Benchmark` and implements `load`.
- Runs are repeatable: fixed ordering and no hidden randomness in benchmarks.
- Bad input fails loudly: unordered dates, missing context, wrong forecast length and NaN all raise an error.
- Heavy dependencies stay optional and are imported only by the model that needs them.

## Ideas for later
More datasets (MoTime, TGTSF, MoAT, Time-MMD, TimeText, News-Signal Library), more models (ARIMA, Moirai),
detrending and deseasonalizing, event forecasting, confidence intervals, and forecasting returns or volatility.
