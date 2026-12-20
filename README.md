# Tax-aware long/short factor-tilt optimizer

Research code for monthly or configurable single-period portfolio optimization with factor forecasts, tracking error, capital gain and loss tax lots, wash-sale accounting, trading and borrowing costs, and exposure limits.

![Dashboard](docs/img/dashboard.png)

The public example is generated locally from a deterministic synthetic market. The same documented CSV schema accepts user-supplied fixed-cohort historical data. The interfaces support long/short books from 100/0 to 250/150 (held at that size by default, or used as ceilings), custom limits, factor weights, tax rates, rebalance frequency, investor types, start mode and optional final liquidation.

The sister GitHub repository for the C++ implementation is `factor_tilt_leveraged_tax_optimizer`.

## Read the model

- [Step-by-step demonstration](docs/walkthrough.md)
- [Mathematical formulation and worked examples](docs/model.md)
- [CSV input schema and data preparation](docs/data_contract.md)
- [Monthly engine: changing stock list, corporate actions, dated risk model](docs/monthly_engine.md)
- [Cross-implementation verification](docs/cross_check.md)
- [Performance measurements](docs/benchmarks.md)

## Python implementation

Python 3.12–3.13, NumPy, pandas, SciPy, CVXPY/Clarabel and an explicitly assembled sparse OSQP backend. The Streamlit dashboard runs on the local machine.

### Install

Run in PowerShell at the repository root.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

### Open the UI

```powershell
.\scripts\run_ui.ps1
```

Or start Streamlit directly:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Open the printed localhost address. Pick a synthetic dataset or enter a local CSV folder, adjust the controls, run the scenario and download the reports. Select OSQP in the numerical backend control for a C++ comparison. The default Clarabel setting follows the reference formulation in the build specification.

### Run without the UI

```powershell
.\.venv\Scripts\python.exe -m talsopt gen --preset small --seed 42 --out data/synth_small
.\.venv\Scripts\python.exe -m talsopt validate-data --data data/synth_small
.\.venv\Scripts\python.exe -m talsopt run --data data/synth_small --config examples/base.json --out out/demo --set run.end_date=2016-12-08 --backend osqp
```

Use `--backend clarabel` for the CVXPY reference. The command also supports `--help`, the default config with no --config argument, and the benchmark subcommand.

### Verify the installation

```powershell
.\.venv\Scripts\python.exe -m pytest -q -m "not slow"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe tools/check_hygiene.py
.\.venv\Scripts\python.exe tools/test_hygiene.py
.\.venv\Scripts\ruff.exe check src app tests tools scripts
```

### Repository layout

```text
src/talsopt/   data adapter, generator, model, QP, backtest and ledger
app/           Streamlit scenario controls and results
examples/      portable scenario configurations
docs/          model, demonstration, diagrams and verification
tests/         known-answer and integration tests
tools/         hygiene and cross-engine comparison
scripts/       local launch utilities
data/          git-ignored local input datasets
out/           git-ignored run reports
bench/         git-ignored timing results
```

## Configuration and reports

The JSON defaults and validation rules are shared with the sister implementation. Use `examples/base.json` or one of the leverage scenarios. Any config key can be overridden using `--set section.key=value`. The engine exports `summary.json`, `equity_curve.csv`, `weights.csv`, `trades.csv`, `tax_ledger.csv` and `rebalance_log.csv`. The summary includes the numerical backend and diagnostics.

For paired runs, Python's direct OSQP backend uses the same sparse variable and row ordering as C++. Both implementations pass the data and matched-backend comparison protocol on the checked examples. The CVXPY/Clarabel reference offers a second numerical solution, with path sensitivity from heuristic signs and wash-sale decisions documented in the verification report.

## Scope and assumptions

Fractional shares and immediate use of realized loss credits. The daily engine uses a fixed universe and fixed benchmark share counts, complete daily prices and dividends, and a static factor covariance and specific risk. Changing membership, corporate actions and a dated risk model are handled by the [monthly engine](docs/monthly_engine.md). Detailed household tax rules, loss carryforwards and live order execution require further modeling. With `exposure.book_rule` set to `required` the long and short books are held at their configured sizes whenever the other limits allow; with `ceiling` they are upper limits only. Infeasible rebalances and residual tracking-error-cap breaches appear in the diagnostics.

## Research references

- Moehle, Kochenderfer, Boyd and Ang (2021), *Journal of Optimization Theory and Applications*, tax-aware portfolio construction via convex optimization.
- Boyd et al. (2017), *Foundations and Trends in Optimization*, multi-period trading via convex optimization.
- Goldberg, Cai and Schneider (2024), *Journal of Asset Management*, 25, 445–459.
- Krasner and Sosner (2024), *Journal of Wealth Management*, 27(1).
- Constantinides (1983), *Journal of Political Economy*, capital gain/loss timing.

This is a simulation for research. It is not tax or investment advice.

## License

MIT. See [LICENSE](LICENSE).
