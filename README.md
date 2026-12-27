# contextualized-forecasting-evals

Scores forecasting models that can read text (news, notes, constraints) alongside a time series.

## Run it

```bash
uv sync
uv run cfeval synthetic-daily --model naive
```

This needs no network or API key. It prints the scores and saves them under `outputs/`.

You can name several benchmarks at once, and `--limit 5` runs only the first 5 tasks of each.
`uv run cfeval --help` lists every option.

## How it works

1. A **benchmark** produces a list of **tasks**. A task is a history of numbers, some text context, and the true future.
2. A **model** gets everything except the true future and returns a **forecast**.
3. The forecast is **scored** against the true future, and the scores are averaged over all tasks.

| File | What it does |
| --- | --- |
| `cfevals/run.py` | The `cfeval` command and the loop above. Start reading here. |
| `cfevals/task.py` | Defines `Task` and `Forecast`, and cuts a long series into tasks without leaking the future |
| `cfevals/benchmarks/` | One file per data source. `__init__.py` lists every benchmark and its settings |
| `cfevals/models.py` | Every model |
| `cfevals/metrics.py` | Every score |

## Benchmarks

| Name | What it asks |
| --- | --- |
| `synthetic-hourly`, `-daily`, `-weekly`, `-monthly` | Forecast a made-up seasonal series. Offline. |
| `fnspid` | Forecast how many news articles one stock gets per day, given the articles so far |
| `cik` | [Context Is Key](https://huggingface.co/datasets/ServiceNow/context-is-key): forecast short series where the text matters |

`fnspid` and `cik` download from Hugging Face on first use. Set `CFEVALS_CACHE` to choose where the files go.

The `cik` score here is plain CRPS, averaged over tasks. It is **not** the official RCRPS, which also scales
each task, weights a region of interest and penalizes broken constraints, so don't compare it with published results.

## Models

| Name | Setup |
| --- | --- |
| `naive` | None. Repeats the last value. |
| `chronos-t5-small` | `uv sync --extra chronos` |
| `gpt-4o-mini` | `uv sync --extra openai` and set `OPENAI_API_KEY` |

## Scores

Lower is better for all of them.

- `mae`, `rmse`: average error, in the units of the series
- `smape`: error relative to the size of the values
- `mase`: error relative to how much the history changes from one season to the next
- `crps`: judges the whole range of samples a model returns; equals `mae` if it returns a single forecast

## Output

`outputs/<benchmark>/<run-id>/<model>/` holds `results.json` (average scores) and `forecasts.jsonl` (one line per task).

## Add your own

- **Model**: write a class with a `predict` method in `models.py` and add it to `MODELS`.
- **Benchmark**: write a `load` function that returns tasks and add it to `BENCHMARKS` in `benchmarks/__init__.py`.
  For one long series, `walk_forward` in `task.py` makes the tasks.
