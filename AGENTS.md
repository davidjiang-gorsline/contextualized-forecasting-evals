# Guide for coding agents

Read `README.md` first: it explains the whole design.

## Keep it simple
- The aim is a repo that one person can read end to end. Prefer a plain function or a dict to a new layer.
- Don't add base classes, registries, config files or options until something in the repo needs them.

## Rules that keep results honest
- Walk-forward validation is the point of the repo. Only `walk_forward` in `engine.py` splits data by date.
  Benchmarks return whole `Series`, and models receive only a `Past`.
- In a `Series`, every date means "known from this moment on".
- Every model subclasses `Model` and has the one method `predict`.
- Runs are repeatable: fixed ordering and no hidden randomness in benchmarks.
- Bad input fails loudly: unordered dates, missing context, wrong forecast length and NaN all raise an error.
- Heavy dependencies stay optional and are imported only by the model that needs them.

## Ideas for later
More datasets (MoTime, TGTSF, MoAT, Time-MMD, TimeText, News-Signal Library), more models (ARIMA, Moirai),
detrending and deseasonalizing, event forecasting, confidence intervals, and forecasting returns or volatility.
