"""The `cfeval` command: load tasks, ask the model, score, save."""

import argparse
import json
from datetime import datetime
from itertools import islice
from pathlib import Path

from cfevals.benchmarks import BENCHMARKS
from cfevals.metrics import score
from cfevals.models import MODELS


def run(tasks, model, output_dir: Path) -> dict:
    """Score `model` on every task. Writes forecasts.jsonl as it goes and results.json at the end."""
    output_dir.mkdir(parents=True, exist_ok=True)
    scores = []
    with open(output_dir / "forecasts.jsonl", "w") as log:
        for task in tasks:
            if not task.context:
                raise ValueError(f"{task.id}: no context available at forecast time")
            forecast = model.predict(task.history, task.context, task.features, len(task.future))
            scores.append(score(task, forecast))
            record = {
                "id": task.id,
                "forecast": forecast.point,
                "actual": task.future,
                "metrics": scores[-1],
                "context_count": len(task.context),
                "justification": forecast.justification,
            }
            log.write(json.dumps(record) + "\n")
            log.flush()
    if not scores:
        raise ValueError("The benchmark produced no tasks; check the window settings")

    metrics = {name: sum(s[name] for s in scores) / len(scores) for name in scores[0]}
    results = {"num_tasks": len(scores), "metrics": metrics}
    (output_dir / "results.json").write_text(json.dumps(results, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a forecasting model on one or more benchmarks.")
    parser.add_argument("benchmarks", nargs="+", choices=BENCHMARKS, metavar="benchmark", help=", ".join(BENCHMARKS))
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--limit", type=int, help="only run the first N tasks")
    parser.add_argument("--run-id", default=datetime.now().strftime("%Y%m%d-%H%M%S"), help="default: current time")
    parser.add_argument("--resume", action="store_true", help="with --run-id: skip benchmarks that already finished")
    windows = parser.add_argument_group("window settings (every benchmark except cik)")
    windows.add_argument("--horizon", type=int, help="steps to forecast")
    windows.add_argument("--step", type=int, help="steps between forecasts")
    windows.add_argument("--min-history", type=int, help="history length at the first forecast")
    windows.add_argument("--max-history", type=int, help="longest history the model sees")
    args = parser.parse_args()

    names = ("horizon", "step", "min_history", "max_history")
    overrides = {name: getattr(args, name) for name in names if getattr(args, name) is not None}
    if overrides and "cik" in args.benchmarks:
        parser.error("cik has fixed tasks, so window settings do not apply to it")
    if any(value < 1 for value in [*overrides.values(), args.limit or 1]):
        parser.error("--limit and window settings must be at least 1")

    model = MODELS[args.model]()
    for name in args.benchmarks:
        output_dir = Path("outputs") / name / args.run_id / args.model
        if args.resume and (output_dir / "results.json").exists():
            print(f"{name}: already finished, skipping")
            continue
        results = run(islice(BENCHMARKS[name](**overrides), args.limit), model, output_dir)
        summary = "  ".join(f"{metric} {value:.4f}" for metric, value in results["metrics"].items())
        print(f"{name} ({results['num_tasks']} tasks)  {summary}\n  saved to {output_dir}")


if __name__ == "__main__":
    main()
