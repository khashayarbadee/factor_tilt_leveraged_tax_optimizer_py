"""Daily portfolio simulation with a single-period optimizer at each rebalance."""

from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

from . import __version__
from .calibrate import calibrate_tilt
from .config import resolve_config
from .dates import days_from_iso, iso_from_days
from .execution import execute
from .inputs import build_qp_inputs
from .io_csv import read_tax_schedule
from .ledger import Ledger
from .metrics import compute_metrics
from .model import alpha_vector, benchmark_weights, tracking_error
from .optimizer import TURNOVER_LIFTED, optimize_rebalance
from .qp import violation
from .report import HEADERS, make_result
from .schema import validate_dataset

BOOK_TOL = 0.005  # a book this far below its required size is reported
BOOK_WARNING = "book is short of the required"


def _limit_warning(wb, cfg):
    """Say so up front when position limits cannot hold the required books."""
    e = cfg["exposure"]
    if e["book_rule"] != "required":
        return None
    shorts = 0
    if e["short_max"] > 0:
        shorts = int(np.ceil(e["short_max"] / max(e["max_pos_short"], 1e-12) - 1e-9))
    # Give the short book the stocks with the least room on the long side.
    long_room = np.sort(np.maximum(e["max_pos_long"], 1.5 * wb))
    if shorts < len(wb) and long_room[shorts:].sum() >= e["long_max"] - 1e-9:
        return None
    return (
        f"Position limits ({e['max_pos_long']:.0%} long, {e['max_pos_short']:.0%} short) are too "
        f"small for a {e['long_max']:.0%}/{e['short_max']:.0%} book on {len(wb)} stocks; raise them"
    )


@dataclass
class Benchmark:
    value: float
    basis: float
    tax: float = 0.0
    dividend_tax: float = 0.0  # running total of the dividend tax it paid

    def step(self, ds, ledger, t):
        wb = benchmark_weights(ds, t - 1)
        rate = ledger.cfg["costs"]["cash_rate_annual"]
        dividends = self.value * float(wb @ (ds.dividend[t] / ds.close[t - 1]))
        self.tax += self.tax * rate / 252 - dividends * ledger.rates(t).div
        self.dividend_tax += dividends * ledger.rates(t).div
        self.basis += dividends
        self.value *= float(wb @ ((ds.close[t] + ds.dividend[t]) / ds.close[t - 1]))

    def liquidate(self, ledger, t):
        self.tax -= (self.value - self.basis) * ledger.rates(t).lt


def _date_bounds(ds, cfg):
    def index(key, default):
        value = cfg["run"][key]
        if value is None:
            return default
        matches = np.flatnonzero(ds.dates == days_from_iso(value))
        if len(matches) != 1:
            raise ValueError(f"{key} does not occur in the dataset")
        return int(matches[0])

    first, last = index("start_date", 0), index("end_date", ds.T - 1)
    if last <= first:
        raise ValueError("Backtest needs at least two trading dates")
    return first, last


def _equity(ledger, bench, t, rebalance):
    nav = ledger.nav(t)
    if nav <= 0 or not np.isfinite(nav):
        raise ValueError("Portfolio NAV became nonpositive or nonfinite")
    w = ledger.positions() * ledger.ds.close[t] / nav
    long, short = float(np.maximum(w, 0).sum()), float(np.maximum(-w, 0).sum())
    return [
        iso_from_days(ledger.ds.dates[t]),
        nav,
        ledger.tax_account,
        nav + ledger.tax_account,
        bench.value,
        bench.value + bench.tax,
        ledger.cash,
        long,
        short,
        long - short,
        int(rebalance),
    ]


def _tax_row(ledger, t, previous):
    current = ledger.counters.values()
    return [
        iso_from_days(ledger.ds.dates[t]),
        *(current - previous),
        ledger.counters.net_loss() / ledger.cfg["run"]["initial_nav"],
        ledger.book.n_lots(),
    ]


def _rebalance(ds, cfg, ledger, t, first, multiplier, rows, backend, tie_breaker, warnings):
    nav = ledger.nav(t)
    if nav <= 0:
        raise ValueError("NAV is nonpositive")
    inp = build_qp_inputs(
        ds, cfg, ledger, t, nav, alpha_vector(ds, cfg, t, multiplier), first, tie_breaker
    )
    res = optimize_rebalance(inp, cfg, backend)
    if res.warning:
        warnings.append(f"{iso_from_days(ds.dates[t])}: {res.warning}")
    if not np.isfinite(res.w).all():
        raise RuntimeError("Optimizer returned invalid weights")
    trades, w, cost = execute(ledger, t, nav, res.w)
    rows["trades"].extend(trades)
    day = iso_from_days(ds.dates[t])
    for i in np.flatnonzero((np.abs(inp.w0) > 1e-9) | (np.abs(w) > 1e-9)):
        rows["weights"].append([day, ds.asset_ids[i], inp.w0[i], w[i], inp.wb[i]])
    _log_rebalance(rows, warnings, day, inp, res, w, cost, tracking_error(ds, w, inp.wb))


def _log_rebalance(rows, warnings, day, inp, res, w, cost, te_exante):
    if TURNOVER_LIFTED in res.warning:
        inp = replace(inp, turnover_max=None)  # not a limit that month
    long, short = float(np.maximum(w, 0).sum()), float(np.maximum(-w, 0).sum())
    if long < inp.long_min - BOOK_TOL or short < inp.short_min - BOOK_TOL:
        warnings.append(
            f"{day}: {BOOK_WARNING} {inp.long_min:.0%}/{inp.short_min:.0%} "
            f"(held {long:.1%}/{short:.1%})"
        )
    viol = max(violation(inp, w), res.qp.max_violation)
    if viol > 1e-5:
        warnings.append(f"{day}: largest constraint violation {viol:.6g}")
    rows["rebalance_log"].append(
        [
            day,
            res.status,
            res.f1,
            res.f2,
            te_exante,
            float(inp.X[:, 0] @ w),
            long,
            short,
            int((res.signs == 1).sum()),
            int((res.signs == -1).sum()),
            float(np.abs(w - inp.w0).sum() / 2),
            cost,
            res.ms1,
            res.ms2,
            res.qp.n_vars,
            res.qp.n_rows,
            viol,
            res.gamma_used,
        ]
    )


def _summary(ds, cfg, rows, pre, post, scale, te, warnings, elapsed):
    logs = rows["rebalance_log"]
    times = [r[12] + r[13] for r in logs]
    result = {
        "config_echo": cfg,
        "data": {
            "n": ds.n,
            "T": len(rows["equity_curve"]),
            "preset": ds.meta.get("preset"),
            "seed": ds.meta.get("seed"),
        },
        "calibrated_tilt": scale,
        "calibrated_te": te,
        "pre_liquidation": pre,
        "counts": {
            "rebalances": len(logs),
            "trades": len(rows["trades"]),
            "relaxed_fallback": sum(r[1] == "relaxed_fallback" for r in logs),
            "failed_hold": sum(r[1] == "failed_hold" for r in logs),
            "book_short": sum(BOOK_WARNING in w for w in warnings),
        },
        "timing": {
            "total_s": elapsed,
            "solve_s_total": sum(times) / 1000,
            "solve_ms_median_per_rebalance": float(np.median(times)) if times else 0.0,
        },
        "warnings": warnings,
        "version": __version__,
    }
    if post is not None:
        result["post_liquidation"] = post
    return result


def run_backtest(ds, cfg, progress=None, *, backend="clarabel", tie_breaker=1e-6):
    start = perf_counter()
    validate_dataset(ds)
    cfg = resolve_config(cfg)
    if cfg["tax"]["savings_growth"] != "cash":
        raise ValueError("tax.savings_growth 'strategy' is offered by the monthly engine only")
    if cfg["run"]["start_mode"] == "aged":
        raise ValueError("run.start_mode 'aged' is offered by the monthly engine only")
    if cfg["tilt"]["mode"] == "exposure":
        raise ValueError("tilt.mode 'exposure' is offered by the monthly engine only")
    first, last = _date_bounds(ds, cfg)
    initial = cfg["run"]["initial_nav"]
    schedule = ds.tax_schedule
    tax_file = cfg["tax"]["schedule_file"]
    if tax_file is not None:
        if ds.directory is not None:
            schedule = read_tax_schedule(ds.directory / tax_file)
        elif tax_file != "tax_schedule.csv" or not schedule:
            raise ValueError("Tax schedule requires a dataset folder")
    ledger = Ledger(ds, cfg, first, schedule=schedule)
    bench = Benchmark(
        initial,
        initial / (1 + cfg["run"]["embedded_gain"])
        if cfg["run"]["start_mode"] == "appreciated"
        else initial,
    )
    m, te, warnings = cfg["tilt"]["strength"], None, []
    limit_warning = _limit_warning(benchmark_weights(ds, first), cfg)
    if limit_warning:
        warnings.append(limit_warning)
    if cfg["tilt"]["mode"] == "te_target":
        m, te, warning = calibrate_tilt(ds, cfg, first, backend)
        if warning:
            warnings.append(warning)
    rows = {key: [] for key in HEADERS}
    previous = np.zeros(7)
    pre = None
    max_loss = 0.0
    for t in range(first, last + 1):
        if t > first:
            ledger.accrue_interest_and_borrow(t)
            ledger.apply_dividends(t)
            bench.step(ds, ledger, t)
        liquidate = t == last and cfg["run"]["liquidate_at_end"]
        rebalance = (t - first) % cfg["run"]["rebalance_days"] == 0 and not liquidate
        if rebalance:
            _rebalance(ds, cfg, ledger, t, t == first, m, rows, backend, tie_breaker, warnings)
        max_loss = max(max_loss, ledger.counters.net_loss())
        if liquidate:
            pre = compute_metrics(
                rows["equity_curve"] + [_equity(ledger, bench, t, False)],
                rows["trades"],
                rows["rebalance_log"],
                ledger.counters,
                initial,
                max_loss,
            )
            tr, _, _ = execute(ledger, t, ledger.nav(t), np.zeros(ds.n), True)
            rows["trades"].extend(tr)
            bench.liquidate(ledger, t)
            max_loss = max(max_loss, ledger.counters.net_loss())
        if rebalance or liquidate:
            rows["tax_ledger"].append(_tax_row(ledger, t, previous))
            previous = ledger.counters.values()
        rows["equity_curve"].append(_equity(ledger, bench, t, rebalance))
        if progress and (rebalance or t == last):
            progress(
                (t - first + 1) / (last - first + 1),
                f"Trading day {t - first + 1}/{last - first + 1}",
            )
    final = compute_metrics(
        rows["equity_curve"],
        rows["trades"],
        rows["rebalance_log"],
        ledger.counters,
        initial,
        max_loss,
    )
    summary = _summary(
        ds,
        cfg,
        rows,
        pre if pre is not None else final,
        final if pre is not None else None,
        m,
        te,
        warnings,
        perf_counter() - start,
    )
    summary["solver_backend"] = backend
    return make_result(rows, summary)
