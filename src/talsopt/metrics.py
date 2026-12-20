"""Annualized performance and financial accounting summaries."""

import numpy as np


def compute_metrics(equity, trades, logs, counters, initial, max_loss, periods_per_year=252):
    # Equity rows share report.HEADERS order.
    e = np.array([r[1:10] for r in equity], dtype=float)
    years = (len(e) - 1) / periods_per_year
    nav, after, bench, bench_after = e[:, 0], e[:, 2], e[:, 3], e[:, 4]

    def cagr(x):
        return float((x[-1] / initial) ** (1 / years) - 1) if years and x[-1] > 0 else None

    def returns(x):
        return np.diff(x) / x[:-1]

    def sample_std(x):
        return float(np.std(x, ddof=1) * np.sqrt(periods_per_year)) if len(x) > 1 else 0.0

    pre, post, bp, ba = [cagr(x) for x in (nav, after, bench, bench_after)]
    excess = pre - bp if pre is not None and bp is not None else None
    excess_after = post - ba if post is not None and ba is not None else None
    te = sample_std(returns(nav) - returns(bench))
    denom = float(nav.mean()) * years
    return {
        "cagr_pretax": pre,
        "cagr_aftertax": post,
        "cagr_bench_pretax": bp,
        "cagr_bench_aftertax": ba,
        "excess_pretax": excess,
        "excess_aftertax": excess_after,
        "tax_alpha": excess_after - excess
        if excess_after is not None and excess is not None
        else None,
        "vol_pretax": sample_std(returns(nav)),
        "tracking_error_realized": te,
        "info_ratio_pretax": excess / te if excess is not None and te > 0 else None,
        "max_drawdown_pretax": float(
            np.min(nav / np.maximum.accumulate(np.r_[initial, nav])[1:] - 1)
        ),
        "turnover_annual_oneway": sum(abs(r[3]) for r in trades) * 0.5 / denom if denom else 0.0,
        "trading_cost_bps_per_year": counters.trading_cost / denom * 10000 if denom else 0.0,
        "borrow_cost_bps_per_year": counters.borrow_cost / denom * 10000 if denom else 0.0,
        "avg_gross_long": float(e[:, 6].mean()),
        "avg_gross_short": float(e[:, 7].mean()),
        "avg_net": float(e[:, 8].mean()),
        "cum_st_gain": counters.st_gain,
        "cum_lt_gain": counters.lt_gain,
        "cum_st_loss": counters.st_loss,
        "cum_lt_loss": counters.lt_loss,
        "wash_disallowed_total": counters.wash,
        "net_capital_loss_pct_final": counters.net_loss() / initial,
        "net_capital_loss_pct_max": max_loss / initial,
        "tax_paid_total": counters.capital_tax + counters.dividend_tax,
        "dividend_tax_total": counters.dividend_tax,
        "n_rebalances": len(logs),
    }
