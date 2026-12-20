from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .backtest import run_backtest
from .config import resolve_config
from .dates import iso_from_days
from .io_csv import load_dataset
from .synth import generate


def benchmark(presets, repeats=3, out="bench/results_py.csv", backend="clarabel", data=None):
    if data and len(presets) != 1:
        raise ValueError("Choose a single preset when benchmarking a shared data folder")
    rows = []
    for preset in presets:
        start = perf_counter()
        ds = load_dataset(data) if data else generate(preset)
        print(f"{preset}: data preparation {perf_counter() - start:.3f} s", flush=True)
        if ds.T < 504:
            raise ValueError("Benchmarks require 504 trading dates")
        for mode in ("agnostic", "aware"):
            cfg = resolve_config(
                {
                    "run": {"start_mode": "appreciated", "end_date": iso_from_days(ds.dates[503])},
                    "tax": {"aversion": float(mode == "aware")},
                }
            )
            best = None
            for _ in range(repeats):
                r = run_backtest(ds, cfg, backend=backend)
                if (
                    best is None
                    or r.summary["timing"]["total_s"] < best.summary["timing"]["total_s"]
                ):
                    best = r
                if r.summary["timing"]["total_s"] > 1800:
                    break
            time = best.summary["timing"]
            counts = best.summary["counts"]
            met = best.summary["pre_liquidation"]
            log = best.rebalance_log
            ms = log["solve_ms_stage1"] + log["solve_ms_stage2"]
            rows.append(
                {
                    "lang": "py",
                    "preset": preset,
                    "n": ds.n,
                    "mode": mode,
                    "days": 504,
                    "rebalances": counts["rebalances"],
                    "total_s": time["total_s"],
                    "solve_s_total": time["solve_s_total"],
                    "solve_ms_median": float(np.median(ms)),
                    "solve_ms_p90": float(np.quantile(ms, 0.9)),
                    "n_vars_median": float(log["n_vars"].median()),
                    "n_rows_median": float(log["n_rows"].median()),
                    "relaxed_fallback": counts["relaxed_fallback"],
                    "failed_hold": counts["failed_hold"],
                    "cagr_pretax": met["cagr_pretax"],
                    "cagr_aftertax": met["cagr_aftertax"],
                }
            )
            print(f"{preset} {mode}: {time['total_s']:.3f} s", flush=True)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
