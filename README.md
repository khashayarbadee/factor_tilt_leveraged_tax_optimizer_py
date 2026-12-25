# Tax-aware long/short factor-tilt optimizer (Python)

[![tests](https://github.com/khashayarbadee/factor_tilt_leveraged_tax_optimizer_py/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/khashayarbadee/factor_tilt_leveraged_tax_optimizer_py/actions/workflows/tests.yml)

A portfolio optimizer and backtester for a taxable investor who holds an index with a factor tilt, long only or with a short book. At each rebalance it weighs the factor forecast, tracking error, trading and borrowing costs, and the tax on every lot it could sell. Between rebalances it keeps the books: cash, tax lots, dividends, borrow fees, taxes and wash sales.

It answers questions such as: how much does tax-aware trading add after tax, how does that change from 100/0 to 250/150, and what is left after a final sale?

![Dashboard](docs/img/dashboard.png)

The picture shows made-up data. This repository holds no market data.

## What it does

- Long and short books of a set size, from 100/0 to 250/150 or any other, or as upper limits.
- Tilt set by strength, by a tracking-error target, or by the exposure to the signal.
- Limits on beta, sectors, positions, turnover and share of daily volume.
- Tax lots with short- and long-term rates, wash sales, and three kinds of investor: all losses usable, long-term gains only, or limited outside gains with losses carried forward.
- Tax-aware and tax-blind runs of the same case, starts from cash or from an appreciated portfolio, and an optional final sale.
- Two engines. The **daily** engine runs a fixed list of stocks. The **monthly** engine runs an index whose members change, with mergers, spin-offs, delistings and a factor risk model that uses only past data.

There is a [C++ version](https://github.com/khashayarbadee/factor_tilt_leveraged_tax_optimizer) with the same settings, files and rules. From the same portfolio both give the same answer ([how this was checked](docs/cross_check.md)).

## Install

Python 3.12 or 3.13. On Windows, in PowerShell, from the repository folder:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

On Linux or macOS:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e . --no-deps
```

`requirements.txt` pins every package this project uses directly. Keep those versions to repeat a result: with another CVXPY or solver version a long tax-aware run can end a few hundredths of a percentage point a year away. Tax-blind runs hardly change.

The commands below are for Windows. On Linux or macOS write `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`.

## Run the dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Pick a made-up data set or a folder of your own, set the case in the sidebar and press **Run backtest**. The dashboard uses the daily engine and stays on your computer.

## Run from the command line

Daily engine, about ten seconds:

```powershell
.\.venv\Scripts\python.exe -m talsopt gen --preset small --seed 42 --out data/synth_small
.\.venv\Scripts\python.exe -m talsopt run --data data/synth_small --config examples/base.json --set run.end_date=2016-12-08 --out out/demo
```

Monthly engine, ten years, about 20 seconds:

```powershell
.\.venv\Scripts\python.exe -m talsopt gen-monthly --stocks 120 --months 121 --out data/monthly_synthetic
.\.venv\Scripts\python.exe -m talsopt run --data data/monthly_synthetic --set exposure.max_pos_long=0.08 --out out/monthly_demo
```

Each run prints its main results and writes `summary.json` and CSV tables to the `--out` folder. Change any setting with `--set section.key=value`, for example `--set tax.aversion=0` for the tax-blind twin. `python -m talsopt --help` lists all commands. CVXPY may print "Solution may be inaccurate"; the engine then checks the answer against every limit itself ([details](docs/monthly_engine.md#settings-that-behave-differently-here)).

## Use it from Python

```python
from talsopt.config import resolve_config
from talsopt.monthly_backtest import run_monthly_backtest
from talsopt.monthly_data import load_monthly_data

data = load_monthly_data("data/monthly_synthetic")
config = resolve_config({"exposure": {"max_pos_long": 0.08}, "tax": {"aversion": 1}})
result = run_monthly_backtest(data, config)
print(result.summary["after_tax_bases"]["pre"]["tax_alpha_compounded"])
```

## Solvers

Clarabel, through CVXPY, is the default and supports every setting. `--backend osqp` solves the same problem with OSQP, for comparisons. It refuses the hard tracking-error limit and the pinned signal exposure, and it does not settle on about 1 rebalance problem in 400. The C++ project solves with OSQP too, but takes both settings and solves the hard cases again at a slower pace.

## Guides

- [Walkthrough](docs/walkthrough.md): run a case and read the output
- [Settings](docs/settings.md): every setting, its default and what it does
- [Mathematical model](docs/model.md), with worked examples
- [Monthly engine](docs/monthly_engine.md): input files, corporate actions, risk model
- [Data files of the daily engine](docs/data_contract.md)
- [Do the Python and C++ engines agree?](docs/cross_check.md)
- [How closely OSQP and Clarabel agree](https://github.com/khashayarbadee/factor_tilt_leveraged_tax_optimizer/blob/main/docs/solver_agreement_osqp_vs_clarabel.md)
- [Speed](docs/benchmarks.md)

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q -m "not slow"
.\.venv\Scripts\python.exe -m pytest -q
```

The first line takes about a minute and a half, the second about two and a half. The tests check hand-calculated tax, wash-sale, merger and portfolio examples, the cash books, that later data never changes earlier trades, and stored results of four cases. GitHub runs them on Windows and Linux.

## Folders

```text
src/talsopt/   the engines, optimizer, tax lots and made-up data
app/           dashboard
examples/      settings files to start from
docs/          guides
tests/         tests
tools/         compare two runs, check the repository for private content
data/, out/    your data and results; Git ignores both
```

## Limits you should know

- A research simulation, not a trading system: it sends no orders.
- Taxes are simplified. Flat rates, or one set of rates a year; no state detail. Losses are used at once unless you choose the `limited_gains` investor. The wash-sale rule is applied per security in one account.
- Shares are fractional, and trades fill at the close plus a cost model.
- The daily engine assumes a fixed list of stocks, no splits or mergers, and a fixed risk model. For history, use the monthly engine.
- The buy-or-sell side of each stock is chosen by a two-step rule, not by an exact search. Small rounding differences can send a long run down another path, so single runs are noisy. Compare averages over many start dates, from one solver ([details](docs/cross_check.md)).
- In the monthly engine, the after-tax results after a final sale whose names end in `_compounded` overstate the final tax, most at high leverage. They are kept for comparison only ([details](docs/monthly_engine.md#output-files)).
- The made-up data shows how the method works. It says nothing about real returns.
- Rebalances that could not be solved, books short of their size and lifted limits are listed under `warnings` in `summary.json`. Read them before you use a result.

## Cite

If you use this code, please cite it. GitHub's "Cite this repository" button gives the entry, from [CITATION.cff](CITATION.cff). Name the version you used, such as v0.2.0. Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## Research behind the method

- Constantinides, G. (1983). Capital market equilibrium with personal tax. *Econometrica*, 51(3).
- Boyd, S., et al. (2017). Multi-period trading via convex optimization. *Foundations and Trends in Optimization*, 3(1).
- Moehle, N., Kochenderfer, M., Boyd, S. and Ang, A. (2021). Tax-aware portfolio construction via convex optimization. *Journal of Optimization Theory and Applications*, 189.
- Goldberg, L., Cai, T. and Schneider, B. (2024). *Journal of Asset Management*, 25, 445-459.
- Krasner, S. and Sosner, N. (2024). *Journal of Wealth Management*, 27(1).

## License

MIT, see [LICENSE](LICENSE). This is a simulation for research. It is not tax or investment advice.
