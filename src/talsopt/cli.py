"""Command line for generation, validation, backtests and performance experiments."""

import argparse
import json

from . import __version__
from .backtest import run_backtest
from .bench import benchmark
from .config import load_config
from .io_csv import load_dataset, write_dataset
from .monthly_backtest import run_monthly_backtest
from .monthly_data import is_monthly_folder, load_monthly_data
from .report import write_run
from .synth import PRESETS, generate
from .synth_monthly import write_monthly_data


def main(argv=None):
    parser = argparse.ArgumentParser(prog="talsopt", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("gen", help="Generate deterministic synthetic equity data")
    gen.add_argument("--preset", choices=PRESETS, default="small")
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--ic-true", type=float, default=0.05)
    gen.add_argument("--out", required=True)
    monthly = sub.add_parser("gen-monthly", help="Generate synthetic monthly data")
    monthly.add_argument("--stocks", type=int, default=120)
    monthly.add_argument("--months", type=int, default=60)
    monthly.add_argument("--seed", type=int, default=42)
    monthly.add_argument("--out", required=True)
    validate = sub.add_parser("validate-data", help="Validate a local dataset")
    validate.add_argument("--data", required=True)
    run = sub.add_parser("run", help="Run a tax-aware backtest")
    run.add_argument("--data", required=True)
    run.add_argument("--config")
    run.add_argument("--out", required=True)
    run.add_argument("--set", action="append", default=[])
    run.add_argument("--backend", choices=["clarabel", "osqp"], default="clarabel")
    bench = sub.add_parser("bench", help="Run the two-year timing protocol")
    bench.add_argument("--preset", choices=[*PRESETS, "all"], default="all")
    bench.add_argument("--repeats", type=int, default=3)
    bench.add_argument("--out", default="bench/results_py.csv")
    bench.add_argument("--backend", choices=["clarabel", "osqp"], default="clarabel")
    bench.add_argument("--data", help="Use one already-generated shared CSV folder")
    args = parser.parse_args(argv)
    try:
        if args.command == "gen":
            data = generate(args.preset, args.seed, args.ic_true)
            write_dataset(data, args.out)
            print(f"Generated {data.n} assets, {data.T} trading dates")
        elif args.command == "gen-monthly":
            write_monthly_data(args.out, args.stocks, args.months, args.seed)
            print(f"Generated {args.months} months in {args.out}")
        elif args.command == "validate-data":
            if is_monthly_folder(args.data):
                data = load_monthly_data(args.data)
                print(f"Valid: {data.n} assets, {data.T} months")
            else:
                data = load_dataset(args.data)
                print(f"Valid: {data.n} assets, {data.T} trading dates")
        elif args.command == "run":
            cfg = load_config(args.config, args.set)
            if is_monthly_folder(args.data):
                data = load_monthly_data(args.data)
                result = run_monthly_backtest(data, cfg, backend=args.backend)
            else:
                data = load_dataset(args.data)
                result = run_backtest(data, cfg, backend=args.backend)
            write_run(result, args.out)
            print(json.dumps(result.summary["pre_liquidation"], indent=2))
        else:
            if args.repeats < 1:
                raise ValueError("Benchmark repeats must be positive")
            benchmark(
                ["small", "medium", "large"] if args.preset == "all" else [args.preset],
                args.repeats,
                args.out,
                args.backend,
                args.data,
            )
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")
