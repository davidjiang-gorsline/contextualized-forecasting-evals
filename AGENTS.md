# Guide for coding agents

Read `README.md` first: it explains the whole design.

## Keep it simple
- The aim is a repo that one person can read end to end. Prefer a plain function or a dict to a new layer.
- Don't add base classes, registries, config files or options until something in the repo needs them.

## Rules that keep results honest
- A model never sees the future: `Task.future` is not passed to `predict`, and context is cut off at forecast time.
- Runs are repeatable: fixed ordering and no hidden randomness in benchmarks.
- Bad input fails loudly: missing context, wrong forecast length and NaN all raise an error.
- Heavy dependencies (`torch`, `openai`) stay optional and are imported only by the model that needs them.

## Ideas for later
More datasets (MoTime, TGTSF, MoAT, Time-MMD, TimeText, News-Signal Library), more models (TimeGPT, ARIMA, Moirai),
detrending and deseasonalizing, event forecasting, confidence intervals, and forecasting returns or volatility.
