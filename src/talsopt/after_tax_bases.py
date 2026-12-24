"""After-tax results on three bases, scored from the monthly path of one run.

The engine keeps tax saved or paid in a side account (`ledger.tax_account`) that grows at the rate the config
names (`tax.savings_growth`). Published studies of tax-aware long/short investing instead count the tax saved or
paid in a month as part of that month's return on the portfolio and compound it. This module scores a run both
ways, plus a cautious side account that earns only the T-bill rate, so one run reports all three:

    compounded             return of a month = (value at month end - tax paid + tax saved) / value at month start
                           - 1, compounded; liquidation is one more return (minus its tax over the value before
                           the sale). The benchmark pays its dividend tax the same way.
    side_account_at_tbill  pre-tax value plus every tax saved or paid, carried at the T-bill rate.
    (the engine's own)     pre-tax value plus the side account at the config's rate (the summary's metrics).

The compounded result after the final sale is kept for comparison only. It scales the book's own final tax up to
the after-tax account, as if the reinvested tax savings carried the book's built-in gain. They were bought later, at
market prices, so it overstates the final tax, most at high leverage.

The trades never depend on any of this.
"""

import numpy as np

SIDES = [
    f"{side}_{term}_{kind}"
    for side in ("long", "short")
    for term in ("st", "lt")
    for kind in ("gain", "loss")
]
# One row per month, after that month's trades (the last row is before any liquidation). Money columns from
# capital_tax_st on are running totals from the start of the run; cash_return is the T-bill return of the month
# that ends on the row's date (0 on the first row).
PATH_COLUMNS = [
    "date",
    "nav",
    "cash_return",
    "capital_tax_st",
    "capital_tax_lt",
    "dividend_tax",
    "trading_cost",
    "borrow_cost",
    "tax_account",
    "bench_value",
    "bench_dividend_tax",
    "bench_tax_account",
    *SIDES,
]
BASES = ("compounded", "side_account_at_tbill")


def path_row(ledger, bench, day, nav, cash_return):
    c = ledger.counters
    return [
        day,
        nav,
        cash_return,
        c.capital_tax_st,
        c.capital_tax_lt,
        c.dividend_tax,
        c.trading_cost,
        c.borrow_cost,
        ledger.tax_account,
        bench.value,
        bench.dividend_tax,
        bench.tax,
        *(c.by_side.get(k, 0.0) for k in SIDES),
    ]


def liquidation_record(before, after, nav_before, nav_after, bench, bench_tax):
    """What the final sale did: `before` and `after` are path rows taken around it."""
    i = {name: k for k, name in enumerate(PATH_COLUMNS)}
    out = {
        "nav_before": nav_before,
        "nav_after": nav_after,
        "capital_tax_st": after[i["capital_tax_st"]] - before[i["capital_tax_st"]],
        "capital_tax_lt": after[i["capital_tax_lt"]] - before[i["capital_tax_lt"]],
        "trading_cost": after[i["trading_cost"]] - before[i["trading_cost"]],
        "bench_value": bench.value,
        "bench_tax": bench_tax,
    }
    out["capital_tax"] = out["capital_tax_st"] + out["capital_tax_lt"]
    for k in SIDES:
        out[k] = after[i[k]] - before[i[k]]
    return out


def after_tax_results(path, liquidation, initial, periods_per_year=12):
    """{"pre": {...}, "post": {...}} on the compounded and T-bill side-account bases.

    `path` maps PATH_COLUMNS to equal-length sequences; `liquidation` is liquidation_record's dict or None.
    "pre" is before liquidation, "post" after it (only with a liquidation).
    """
    p = {c: np.asarray(path[c], dtype=float) for c in PATH_COLUMNS[1:]}
    n = len(p["nav"])
    years = (n - 1) / periods_per_year

    def cagr(x):
        return float((x / initial) ** (1 / years) - 1) if years and x > 0 else None

    def monthly(column):
        return np.diff(np.r_[0.0, p[column]])

    tax = monthly("capital_tax_st") + monthly("capital_tax_lt") + monthly("dividend_tax")
    bench_tax = monthly("bench_dividend_tax")
    nav, bench = p["nav"], p["bench_value"]
    start, bench_start = np.r_[initial, nav[:-1]], np.r_[initial, bench[:-1]]
    compounded = initial * float(np.prod((nav - tax) / start))
    bench_compounded = initial * float(np.prod((bench - bench_tax) / bench_start))
    costs = monthly("trading_cost") + monthly("borrow_cost")
    gross = initial * float(np.prod((nav + costs) / start))
    side = bench_side = 0.0
    for k in range(n):
        side = side * (1 + p["cash_return"][k]) - tax[k]
        bench_side = bench_side * (1 + p["cash_return"][k]) - bench_tax[k]

    values = {
        "pre": (
            nav[-1],
            bench[-1],
            compounded,
            bench_compounded,
            nav[-1] + side,
            bench[-1] + bench_side,
        )
    }
    if liquidation is not None:
        sold, owed, bench_owed = (
            liquidation["nav_after"],
            liquidation["capital_tax"],
            liquidation["bench_tax"],
        )
        values["post"] = (
            sold,
            bench[-1],
            compounded * (sold - owed) / liquidation["nav_before"],
            bench_compounded * (1 - bench_owed / bench[-1]),
            sold + side - owed,
            bench[-1] + bench_side - bench_owed,
        )
    out = {}
    for stage, (pre, bench_pre, *after) in values.items():
        excess_pretax = _minus(cagr(pre), cagr(bench_pre))
        row = {}
        for k, basis in enumerate(BASES):
            mine, theirs = cagr(after[2 * k]), cagr(after[2 * k + 1])
            row[f"cagr_aftertax_{basis}"] = mine
            row[f"cagr_bench_aftertax_{basis}"] = theirs
            row[f"excess_aftertax_{basis}"] = _minus(mine, theirs)
            row[f"tax_alpha_{basis}"] = _minus(_minus(mine, theirs), excess_pretax)
        out[stage] = row
    out["pre"]["cagr_pretax_gross_of_costs"] = cagr(gross)
    out["pre"]["excess_pretax_gross_of_costs"] = _minus(cagr(gross), cagr(bench[-1]))
    return out


def _minus(a, b):
    return a - b if a is not None and b is not None else None
