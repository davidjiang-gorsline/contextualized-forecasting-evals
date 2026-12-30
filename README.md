# contextualized-forecasting-evals

Walks a forecasting model forward through time and scores it. At every cutoff date the model gets only the
numbers and text known by then. The engine does the cutting, not the benchmark or the model.

## Run it

```bash
uv sync
uv run cfeval synthetic-daily --model naive
```

This needs no network or API key. It prints the scores and saves them under `outputs/`.

You can name several benchmarks at once, and `--limit 5` stops after 5 forecasts on each.
`uv run cfeval --help` lists every option.

## How it works

```
benchmark --Series--> engine --Past--> model --Forecast--> engine --> scores
```

1. A **benchmark** loads its data as one or more `Series`: dates, values and dated text, oldest first.
2. The **engine** puts a cutoff in the series and cuts out a `Past`: only what is dated at or before the cutoff.
3. The **model** receives that `Past` and returns a `Forecast` for the next few dates.
4. The engine scores it, moves the cutoff one step forward and repeats until the series ends.

| File | What it does |
| --- | --- |
| `cfevals/interfaces.py` | `Series`, `Past`, `Forecast` and the `Model` base class. Start reading here. |
| `cfevals/engine.py` | The walk-forward loop |
| `cfevals/metrics.py` | The scores |
| `cfevals/benchmarks/` | One file per data source |
| `cfevals/models/` | One file per model |
| `cfevals/cli.py` | The `cfeval` command |

## What the engine guarantees

- A model never receives values, features or text dated after the cutoff, and never sees the true future.
- A series whose dates are out of order or repeated is refused.
- Every forecast has some text context, or the run stops.

Each line of `forecasts.jsonl` records the cutoff and the date of the latest text the model saw, so you can check.

Two things are outside its reach. It trusts the dates a benchmark gives, so text must be dated by when it became
available. And a pretrained model may have seen the period you test on during its own training.

## Benchmarks

| Name | What it asks |
| --- | --- |
| `synthetic-hourly`, `-daily`, `-weekly`, `-monthly` | Forecast a made-up seasonal series. Offline. |
| `fnspid` | Forecast how many news articles one stock gets per day, given the articles so far |
| `cik` | [Context Is Key](https://huggingface.co/datasets/ServiceNow/context-is-key): many short series where the text matters, each with one cutoff fixed by the dataset |

`fnspid` and `cik` download from Hugging Face on first use. Set `CFEVALS_CACHE` to choose where the files go.

## Models

| Name | Default version | Reads the text? | Setup |
| --- | --- | --- | --- |
| `naive` | Repeats the last value | No | None |
| `openai` | `gpt-4o-mini` | Yes | `uv sync --extra openai`, `OPENAI_API_KEY` |
| `chronos` | `amazon/chronos-t5-small` | No | `uv sync --extra chronos` |
| `timestral` | `mistralai/Timestral-123M` | No | `uv sync --extra timestral` |
| `timegpt` | `timegpt-2.1` | No | `uv sync --extra timegpt`, `NIXTLA_API_KEY` |

Pick another version after a colon, such as `--model openai:gpt-4o` or `--model timestral:mistralai/Timestral-5M`.
`openai` and `timegpt` make at least one paid API call per forecast, so try them with `--limit` first.

## Scores

Lower is better for all of them.

- `mae`, `rmse`: average error, in the units of the series
- `smape`: error relative to the size of the values
- `mase`: error relative to how much the history changes from one season to the next
- `crps`: judges the whole range of samples a model returns; equals `mae` if it returns a single forecast
- `rcrps` (`cik` only): the benchmark's official score. It is CRPS with extra weight on the period that matters,
  a penalty for forecasts that break the task's limits, and scaling that makes tasks comparable

On `cik` the average uses the dataset's task weights, and `rcrps` is the one to report. The others mix series
measured in different units. Models that return quantiles are scored on 100 samples read off them.

## Results

Run on 2026-12-30 with each model's default version. Lower is better, and bold marks the best.

**`cik`**: all 355 series (71 tasks, 5 versions of each)

| Model | RCRPS |
| --- | --- |
| `naive` | 0.332 |
| `chronos` | **0.327** |
| `timestral` | 0.329 |

These are too close to call: resampling the tasks moves the gaps by far more than their size. None of the three
reads the text, which this benchmark is built around, so treat them as the no-text baseline.
The benchmark's authors [published](https://github.com/ServiceNow/context-is-key-forecasting#official-results)
per-series scores for the same Chronos model, which average 0.328.

**`fnspid`**: articles per day about one stock (Agilent, `A`), 440 forecasts of 3 days each, cutoffs from
2022-09-30 to 2023-12-13

| Model | MAE | MASE | CRPS |
| --- | --- | --- | --- |
| `naive` | 1.154 | 1.338 | 1.154 |
| `chronos` | 1.016 | 1.177 | 0.618 |
| `timestral` | **0.740** | **0.876** | **0.539** |

Most days have no articles, so always forecasting zero gets an MAE of 0.848. Only `timestral` beats that.

**Synthetic**, `naive` only

| Benchmark | Forecasts | MAE | MASE | CRPS |
| --- | --- | --- | --- | --- |
| `synthetic-hourly` | 187 | 1.365 | 1.134 | 1.365 |
| `synthetic-daily` | 107 | 2.123 | 3.130 | 2.123 |
| `synthetic-weekly` | 149 | 0.843 | 0.318 | 0.843 |
| `synthetic-monthly` | 109 | 2.110 | 2.803 | 2.110 |

`openai` and `timegpt` have not been run yet because they need API keys. `chronos` draws random samples, so its
scores change slightly from run to run.

To repeat a real-data run: `uv run cfeval cik fnspid --model timestral`. On 4 CPU cores with all runs side by side,
the slowest (`chronos` on `cik`) took 9 minutes.

## Add your own

**A model** is a class with one method. Put it in a file in `cfevals/models/` and add it to `MODELS` in `__init__.py`:

```python
class MyModel(Model):
    def predict(self, past: Past) -> Forecast:
        return Forecast(point=[sum(past.values) / len(past.values)] * past.horizon)
```

**A benchmark** is a function that returns `Series`. Put it in a file in `cfevals/benchmarks/` and add it to
`BENCHMARKS` in `__init__.py`:

```python
def load() -> list[Series]:
    return [Series(id="sales", times=..., values=..., context=[(date, "text"), ...], horizon=7, min_history=60)]
```

It never splits the data itself; the engine does that.
