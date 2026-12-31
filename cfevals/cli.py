"""The `cfeval` command."""

import argparse
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from cfevals.benchmarks import BENCHMARKS
from cfevals.engine import run
from cfevals.models import MODELS, load_model


def main() -> None:
    load_dotenv(Path(__file__).parents[1] / ".env", override=True)  # .env wins over keys exported in the shell
    parser = argparse.ArgumentParser(description="Walk a forecasting model forward through one or more benchmarks.")
    parser.add_argument("benchmarks", nargs="+", choices=BENCHMARKS, metavar="benchmark", help=", ".join(BENCHMARKS))
    parser.add_argument("--model", required=True, help=f"{', '.join(MODELS)}, or openrouter:<any OpenRouter model id>")
    parser.add_argument("--limit", type=int, help="stop after N forecasts per benchmark")
    parser.add_argument("--run-id", default=datetime.now().strftime("%Y%m%d-%H%M%S"), help="default: current time")
    parser.add_argument("--resume", action="store_true", help="with --run-id: skip benchmarks that already finished")
    windows = parser.add_argument_group("walk-forward settings (not for benchmarks that fix their own cutoffs)")
    windows.add_argument("--step", type=int, help="values the cutoff moves forward each time (default: 1)")
    windows.add_argument("--horizon", type=int, help="steps to forecast from each cutoff")
    windows.add_argument("--min-history", type=int, help="values available at the first cutoff")
    windows.add_argument("--max-history", type=int, help="most recent values the model sees")
    args = parser.parse_args()

    settings = {name: getattr(args, name) for name in ("step", "horizon", "min_history", "max_history")}
    settings = {name: value for name, value in settings.items() if value is not None}
    fixed = [name for name in args.benchmarks if BENCHMARKS[name].fixed_cutoff]
    if settings and fixed:
        parser.error(f"walk-forward settings do not apply to {', '.join(fixed)}: the dataset fixes each cutoff")
    if any(value < 1 for value in [*settings.values(), args.limit or 1]):
        parser.error("--limit and walk-forward settings must be at least 1")
    if args.model.partition(":")[0] not in MODELS:
        parser.error(f"unknown model {args.model!r}, choose from {', '.join(MODELS)}")

    step = settings.pop("step", 1)
    model = load_model(args.model)
    for name in args.benchmarks:
        output_dir = Path("outputs") / name / args.run_id / args.model.replace(":", "-").replace("/", "-")
        if args.resume and (output_dir / "results.json").exists():
            print(f"{name}: already finished, skipping")
            continue
        results = run(BENCHMARKS[name], model, output_dir, step, args.limit, **settings)
        summary = "  ".join(f"{metric} {value:.4f}" for metric, value in results["metrics"].items())
        print(f"{name} ({results['num_forecasts']} forecasts)  {summary}\n  saved to {output_dir}")
