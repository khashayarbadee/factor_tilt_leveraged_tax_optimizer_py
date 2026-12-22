"""Monthly simulation on a changing stock list, with the same optimizer and tax-lot accounting.

Each step: trade at the close of a rebalance date using only what was known then, then apply what
happened until the next date (interest, borrow fees, dividends, spin-offs, mergers, delistings).
"""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import pandas as pd

from .after_tax_bases import PATH_COLUMNS, after_tax_results, liquidation_record, path_row
from .backtest import (
    Benchmark,
    _equity,
    _limit_warning,
    _log_rebalance,
    _summary,
    _tax_row,
)
from .book import book_sides
from .config import resolve_config
from .corporate_actions import (
    capital_gain_distribution,
    cash_with_stock_kept,
    merger,
    reduce_basis,
    spin_off,
)
from .dates import days_from_iso, iso_from_days
from .execution import execute
from .factor_risk_model import INDUSTRIES, RISK_ONLY_NAMES, FactorRiskModel, style_scores
from .io_csv import read_tax_schedule
from .ledger import Ledger
from .lots import Lot
from .metrics import compute_metrics
from .optimizer import (
    TE_LIMIT_SLACK,
    TURNOVER_LIFTED,
    holding_horizon,
    optimize_rebalance,
    te_limit,
    tracking_error,
)
from .qp import QpInputs, solve_qp
from .report import HEADERS, make_result
from .tax import lot_tax_rate
from .wash import optimizer_flags

PERIODS_PER_YEAR = 12
RECALIBRATE_MONTHS = 12  # how often the tilt is reset to the tracking-error target
CALIBRATION_TOL = 0.001  # tracking error, in decimals
# A month misses a pinned signal exposure when it is off by more than this share of the target
# (plus 0.0001, for a target of zero).
EXPOSURE_TOL = 0.01
# A share ratio is used only if ratio x new price is within this range of the stated value.
RATIO_CHECK = (0.5, 2.0)
EXPOSURE_MISSED = "Pinned signal exposure not reached"
ACTION_COLUMNS = ["date", "asset_id", "event", "treatment", "shares", "value_per_share"]
RISK_COLUMNS = ["date", "predicted_te", "active_return", "standardized"]
LIMIT_COLUMNS = ["date", "index_beta", "portfolio_beta", "beta_gap", "largest_industry_gap"]
LIMIT_SLACK = 1e-5  # a gap this far past its limit counts as outside it


@dataclass
class _Prices:
    """The part of a dataset that the ledger and the trade code read."""

    asset_ids: list
    dates: np.ndarray  # every rebalance date plus the final period end
    close: np.ndarray
    borrow_fee_annual: np.ndarray
    tax_schedule: dict
    lots_init: list

    @property
    def n(self):
        return len(self.asset_ids)


def months_between_rebalances(cfg):
    return max(1, round(cfg["run"]["rebalance_days"] / 21))


def composite_signal(data, cfg, t):
    """Weighted factor score, standardized over the members. Zero for everyone else."""
    weights = cfg["signal"]["factor_weights"]
    unknown = set(weights) - set(data.signal_names)
    if unknown:
        raise ValueError(f"Unknown signals: {sorted(unknown)}")
    names = [name for name, value in weights.items() if value > 0]
    out = np.zeros(data.n)
    if not names:
        return out
    vector = np.array([weights[name] for name in names])
    combined = style_scores(data, t, names, cfg["signal"]["winsor"]) @ vector / vector.sum()
    members = data.member[t]
    sd = np.std(combined[members])
    if sd > 1e-12:
        out[members] = (combined[members] - np.mean(combined[members])) / sd
    return out


def build_inputs(data, model, cfg, ledger, t, nav, multiplier, from_cash, tie_breaker):
    """Optimizer inputs for date t: today's members plus everything still held.

    Returns (inputs, universe, linear cost, impact cost); the last three map back to all assets.
    """
    e, tax, cost = cfg["exposure"], cfg["tax"], cfg["costs"]
    positions = ledger.positions()
    member, tradeable = data.member[t], data.tradeable[t]
    universe = np.flatnonzero((member & tradeable) | (positions != 0))
    price = data.close[t, universe]
    day = ledger.ds.dates[t]
    w0 = positions[universe] * price / nav
    wb = data.weight[t, universe]
    X, variances, specific = model.for_optimizer(t, universe)
    signal = composite_signal(data, cfg, t)[universe]
    # Pinned exposure: no return forecast; the signal is held at a set exposure with the least
    # risk, cost and tax.
    pinned = cfg["tilt"]["mode"] == "exposure"
    alpha = (
        np.zeros(len(universe)) if pinned else multiplier * cfg["tilt"]["ic"] * specific * signal
    )
    adv = data.adv_usd[t, universe]
    kappa = (
        np.maximum(
            cost["spread_mult"] * data.half_spread_bps[t, universe] + cost["commission_bps"],
            cost["min_cost_bps"],
        )
        / 10000
    )
    total = np.sqrt(X**2 @ variances + specific**2)
    q = cost["impact_coeff"] * total / np.sqrt(252) * nav / adv
    borrow = (
        data.borrow_fee[t, universe]
        if cost["borrow_source"] == "asset"
        else np.full(len(universe), cost["borrow_cost_annual"])
    )
    flags = np.array([optimizer_flags(ledger, i, day) for i in universe], dtype=bool)
    # Stocks that left the index, or were received in a merger, may be kept but not increased.
    block_add = flags[:, 0] | ~member[universe] | ~tradeable[universe]
    lot_asset, values, rates = [], [], []
    st_net = ledger.short_term_net(day)
    for j, i in enumerate(universe):
        for lot in ledger.book.lots(i):
            lot_asset.append(j)
            values.append(lot.shares * price[j] / nav)
            rates.append(
                lot_tax_rate(
                    lot,
                    price[j],
                    day,
                    ledger.rates(t),
                    tax["investor_type"],
                    flags[j, 3],
                    st_net,
                )
            )
    upper_long = np.maximum(np.maximum(e["max_pos_long"], 1.5 * wb), w0)
    upper_short = np.maximum(e["max_pos_short"], -w0)
    trade_cap = np.where(tradeable[universe], e["participation_max"] * adv / nav, 0.0)
    block_long, block_short, exit_names = flags[:, 1], flags[:, 2], None
    required = e["book_rule"] == "required"
    if required:
        block_long, block_short, exit_names = book_sides(
            w0,
            # New shorts go to the lowest forecasts, also when the tilt is off (pinned exposure, or a
            # zero multiplier when the target is below the least risk). A zero forecast would leave
            # the side rule only the data order, so it ranks by the signal itself: the same order
            # as any tilted month, whose sides stay exactly as before.
            alpha if multiplier > 0 and not pinned else specific * signal,
            upper_long,
            upper_short,
            trade_cap,
            e["long_max"],
            e["short_max"],
            block_long,
            block_short,
            block_add,
            zone_share=e["short_zone_share"],
        )
    inputs = QpInputs(
        X,
        variances,
        specific**2,
        wb,
        w0,
        np.sign(w0),
        alpha,
        holding_horizon(cfg, months_between_rebalances(cfg) / PERIODS_PER_YEAR),
        cfg["risk"]["aversion"],
        tax["aversion"],
        kappa,
        q,
        borrow,
        tie_breaker,
        np.array(lot_asset, dtype=int),
        np.array(values),
        np.array(rates),
        upper_long,
        upper_short,
        trade_cap,
        e["long_max"],
        e["short_max"],
        e["net_min"],
        e["net_max"],
        e["beta_tol"],
        data.sector[t, universe],
        e["sector_active_max"],
        None if from_cash else e["turnover_max"],
        cost["financing_spread_annual"],
        block_add,
        block_long,
        block_short,
        long_min=e["long_max"] if required else 0.0,
        short_min=e["short_max"] if required else 0.0,
        exit_names=exit_names,
        te_limit=te_limit(cfg),
        exposure_signal=signal,
        exposure_target=cfg["tilt"]["exposure"] if pinned else None,
        exposure_at_least=cfg["tilt"]["exposure_bound"] == "at_least",
    )
    return inputs, universe, kappa, q


# Share of the most risk the limits allow that an out-of-reach target is run at.
MOST_RISK_SHARE = 0.95


def calibrate(data, model, cfg, ledger_view, schedule, t, start, backend):
    """Tilt multiplier whose cost-free, tax-free portfolio on date t has the target risk."""
    flat = deepcopy(cfg)
    flat["run"]["start_mode"] = "cash"
    empty = Ledger(ledger_view, flat, t, schedule)
    nav = flat["run"]["initial_nav"]
    inp = build_inputs(data, model, flat, empty, t, nav, 1.0, True, 0.0)[0]
    zero = np.zeros(inp.n)
    # The ideal portfolio has no risk limit: the limit would hide how strong the tilt is.
    inp = replace(inp, gamma_tax=0, kappa=zero, q=zero, f=zero, fin_spread=0, te_limit=None)
    target = cfg["tilt"]["te_target"]

    def evaluate(m):
        probe = replace(inp, alpha=inp.alpha * m)
        result = solve_qp(
            probe, backend=backend, eps=cfg["solver"]["eps"], max_iter=cfg["solver"]["max_iter"]
        )
        if not result.ok:
            return None
        return tracking_error(probe, result.w)

    return search_tilt_multiplier(evaluate, target, start)


def search_tilt_multiplier(evaluate, target, start):
    """Search for the tilt multiplier m whose risk evaluate(m) equals the target.

    evaluate(m) gives the tracking error of the ideal portfolio for multiplier m, or None when it cannot be solved.
    Returns (multiplier, tracking error, warning); the warning is empty when the target was met.
    """
    unreachable = "Target tracking error is unreachable under exposure limits"

    def weakest_at_most(m, te):
        # The target is above the most risk the limits allow. Near that limit a stronger tilt adds
        # almost no risk, only a larger alpha that swamps costs and taxes (and, carried from year
        # to year, grows without end until the solver fails). Keep the weakest tilt, within a
        # factor of two, that still gives MOST_RISK_SHARE of that most risk.
        floor = MOST_RISK_SHARE * te
        for _ in range(40):
            half = evaluate(m / 2)
            if half is None or half < floor:
                break
            m, te = m / 2, half
        return m, te, unreachable

    hi = start if start > 0 else 1.0
    te_hi = evaluate(hi)
    for _ in range(12):
        if te_hi is not None:
            break
        hi /= 2  # the carried-over multiplier may be too strong for the solver on this date
        te_hi = evaluate(hi)
    if te_hi is None:
        raise ValueError("Tilt calibration is infeasible under current constraints")
    lo, te_lo, rise = 0.0, None, None
    for _ in range(8):
        if te_hi >= target - CALIBRATION_TOL:
            break
        lo, te_lo, hi = hi, te_hi, hi * 2
        te_hi = evaluate(hi)
        if te_hi is None:
            # A much stronger tilt cannot be solved either: this risk level is out of reach.
            return weakest_at_most(lo, te_lo)
        before, rise = rise, te_hi - te_lo
        if rise < CALIBRATION_TOL and before is not None and rise <= before:
            # Doubling the tilt adds almost no risk, and less than the doubling before: the book is at
            # the most its limits allow. A weak tilt near the lowest risk a book can take also adds
            # little, but there each doubling adds more than the one before, so it is not the top.
            return weakest_at_most(lo, te_lo)
    if te_hi < target - CALIBRATION_TOL:
        return weakest_at_most(hi, te_hi)
    if abs(te_hi - target) <= CALIBRATION_TOL:
        return hi, te_hi, ""
    if te_lo is None:
        te_lo = evaluate(0.0)
        if te_lo is None:
            raise ValueError("Tilt calibration is infeasible under current constraints")
        if target <= te_lo + CALIBRATION_TOL:
            short = target < te_lo - CALIBRATION_TOL
            return 0.0, te_lo, "Target is below minimum feasible tracking error" if short else ""
    # Regula falsi; halving the stale end (Illinois rule) stops it from sticking.
    gap_lo, gap_hi, side = te_lo - target, te_hi - target, 0
    m, te = hi, te_hi
    for _ in range(25):
        m = lo - gap_lo * (hi - lo) / (gap_hi - gap_lo)
        te = evaluate(m)
        if te is None:
            raise ValueError("Tilt calibration is infeasible under current constraints")
        if abs(te - target) <= CALIBRATION_TOL:
            break
        if te < target:
            lo, gap_lo = m, te - target
            gap_hi = gap_hi / 2 if side == -1 else gap_hi
            side = -1
        else:
            hi, gap_hi = m, te - target
            gap_lo = gap_lo / 2 if side == 1 else gap_lo
            side = 1
    return m, te, ""


def period_events(data):
    """What happens in each period, in date order: other cash, then distributions, then exits."""
    out = [[] for _ in range(data.T)]
    for (t, asset), items in data.events.items():
        for item in items:
            order = 0 if item.event == "other_cash" else 1
            out[t].append((item.day, order, asset, item))
    for t, asset in data.exit_type:
        out[t].append((data.exit_day[t, asset], 2, asset, None))
    for items in out:
        items.sort(key=lambda x: x[:3])
    return out


def _receivable(data, p, new, ratio, value):
    """The received security, if it has a price and the share ratio agrees with the value."""
    if new < 0 or ratio <= 0 or value <= 0:
        return -1
    t = p + 1
    if not ((t < data.T and data.listed[t, new]) or data.has_return[p, new]):
        return -1
    low, high = RATIO_CHECK
    return new if low <= ratio * data.close[t, new] / value <= high else -1


def advance(data, cfg, ledger, p, events, actions):
    """Apply everything between rebalance date p and the next one."""
    view = ledger.ds
    t = p + 1
    start_day, end_day = view.dates[p], view.dates[t]
    years = (end_day - start_day) / 365
    costs = cfg["costs"]
    rate = data.cash_return[p]
    spread = costs["financing_spread_annual"] * years if ledger.cash < 0 else 0.0
    ledger.cash += ledger.cash * (rate + spread)
    if cfg["tax"]["savings_growth"] == "cash":
        ledger.tax_account *= 1 + rate

    positions = ledger.positions()
    fee = data.borrow_fee[p] if costs["borrow_source"] == "asset" else costs["borrow_cost_annual"]
    borrow = float(np.sum(fee * np.maximum(-positions, 0) * data.close[p])) * years
    ledger.cash -= borrow
    ledger.counters.borrow_cost += borrow
    # Dividends and returns of capital go to whoever held the stock when the period began.
    ledger.receive_dividends(positions * data.dividend[p], end_day)
    for i in np.flatnonzero((positions != 0) & (data.return_of_capital[p] > 0)):
        reduce_basis(ledger, i, data.return_of_capital[p, i], end_day)

    def note(day, asset, event, treatment, shares, value):
        actions.append(
            [iso_from_days(day), data.asset_ids[asset], event, treatment, shares, float(value)]
        )

    distributed = Counter()
    for day, _, asset, item in events[p]:
        held = ledger.book.position_shares(asset)
        if abs(held) <= 1e-10:
            continue
        if item is None:  # the stock leaves: merger, delisting or end of its prices
            price = data.end_value[p, asset]
            terms = data.merger_terms.get((asset, day))
            new, ratio, cash, stock = -1, 0.0, 0.0, 0.0
            if terms is not None:
                new = _receivable(data, p, terms.new_asset, terms.ratio, terms.value)
                ratio, cash, stock = terms.ratio, terms.cash, terms.value
            treatment = merger(ledger, asset, new, ratio, cash, stock, price, t, day)
            note(day, asset, data.exit_type[p, asset], treatment, held, price)
        elif item.event == "other_cash":
            if item.tax_code in ("N", "R"):
                reduce_basis(ledger, asset, item.cash, day)
                treatment = "lowers_basis"
            elif item.tax_code == "C":
                capital_gain_distribution(ledger, asset, item.cash, day)
                treatment = "capital_gain"
            else:
                cash_with_stock_kept(ledger, asset, item.cash, data.close[t, asset], day)
                treatment = "gain_up_to_cash"
            note(day, asset, item.event, treatment, held, item.cash)
        else:
            # No distributed value in the returns file: an exchange offer the holder did not take.
            if (p, asset) not in data.exit_type and data.distributed_value[p, asset] <= 0:
                continue
            child = _receivable(data, p, item.new_asset, item.ratio, item.value)
            spin_off(ledger, asset, child, item.ratio, item.cost_share, item.value, day)
            distributed[asset] += item.value
            note(day, asset, item.event, "shares" if child >= 0 else "cash", held, item.value)

    # Value the returns file shows as received but that has no event line: take it as cash.
    for i in np.flatnonzero((positions != 0) & (data.distributed_value[p] > 0)):
        missing = data.distributed_value[p, i] - distributed[i]
        held = ledger.book.position_shares(i)
        if missing > 1e-6 and abs(held) > 1e-10:
            cash_with_stock_kept(ledger, i, missing, data.close[t, i], end_day)
            note(end_day, i, "other_distribution", "gain_up_to_cash", held, missing)

    if t < data.T:  # a holding with no price row on the next date is sold at its last value
        for i in np.flatnonzero(ledger.positions() != 0):
            if not data.listed[t, i]:
                held = ledger.book.position_shares(i)
                ledger.close_position(i, abs(held), t)
                note(end_day, i, "no_price", "sold", held, data.close[t, i])


def _benchmark_step(data, ledger, bench, p):
    """Index members at their weights: same prices and dividend tax as the portfolio."""
    weight = data.weight[p]
    dividends = bench.value * float(weight @ (data.dividend[p] / data.close[p]))
    reinvest = ledger.cfg["tax"]["savings_growth"] == "strategy"
    growth = float(weight @ data.total_return[p]) if reinvest else data.cash_return[p]
    bench.tax += bench.tax * growth - dividends * ledger.rates(p).div
    bench.dividend_tax += dividends * ledger.rates(p).div
    bench.basis += dividends
    bench.value *= 1 + float(weight @ data.total_return[p])


def _risk_summary(rows, official, benchmark, limit=None):
    out = {}
    if len(rows) > 1:
        predicted = np.array([r[1] for r in rows])
        active = np.array([r[2] for r in rows])
        z = np.array([r[3] for r in rows])
        realized = float(active.std(ddof=1) * np.sqrt(PERIODS_PER_YEAR))
        out = {
            "months": len(rows),
            "predicted_te_mean": float(predicted.mean()),
            "predicted_te_max": float(predicted.max()),
            "realized_te_of_holdings": realized,
            "realized_over_predicted_te": realized / float(predicted.mean()),
            # 1 means the risk model's size is right; above 1 it promised too little risk.
            "bias_statistic": float(z.std(ddof=1)),
        }
        if limit is not None:
            out["te_limit"] = limit
            out["months_predicted_te_above_limit"] = int((predicted > limit + TE_LIMIT_SLACK).sum())
    if len(official) > 1:
        gap = np.array(benchmark) - np.array(official)
        out["benchmark_minus_official_index_te"] = float(
            gap.std(ddof=1) * np.sqrt(PERIODS_PER_YEAR)
        )
    return out


def _limit_row(day, inp, w):
    """Beta against the index's beta, and the largest industry gap, after the trade."""
    active = w - inp.wb
    industry = max(abs(active[inp.sector == s].sum()) for s in np.unique(inp.sector))
    return [
        day,
        float(inp.X[:, 0] @ inp.wb),
        float(inp.X[:, 0] @ w),
        float(inp.X[:, 0] @ active),
        float(industry),
    ]


def _limit_summary(rows, cfg):
    """Did the beta band and the industry limit hold at every rebalance?"""
    beta_band = cfg["exposure"]["beta_tol"]
    industry_limit = cfg["exposure"]["sector_active_max"]
    if not rows:
        return {}
    beta_gap = np.abs([r[3] for r in rows])
    industry_gap = np.array([r[4] for r in rows])
    return {
        # Beta must stay within this distance of the index's own beta (0.05 = 0.95 to 1.05 times).
        "beta_band_allowed": float(beta_band),
        "beta_gap_largest": float(beta_gap.max()),
        "months_beta_outside": int((beta_gap > beta_band + LIMIT_SLACK).sum()),
        # Each industry's weight may differ from the index's by this much of the portfolio value.
        "industry_limit_allowed": float(industry_limit),
        "industry_gap_largest": float(industry_gap.max()),
        "months_industry_outside": int((industry_gap > industry_limit + LIMIT_SLACK).sum()),
    }


def _date_range(data, cfg):
    start, end = cfg["run"]["start_date"], cfg["run"]["end_date"]
    first = 0 if start is None else int(np.searchsorted(data.dates, days_from_iso(start)))
    if end is None:
        stop = data.T  # the end of the last period
    else:
        stop = int(np.searchsorted(data.dates, days_from_iso(end), side="right")) - 1
    if stop <= first:
        raise ValueError("Backtest needs at least one month between start_date and end_date")
    return first, stop


def run_monthly_backtest(
    data, cfg, progress=None, *, backend="clarabel", tie_breaker=1e-6, start_book=None
):
    """Simulate one path. An "aged" start begins from `start_book`, the `final_book` of an earlier run
    that ended on this run's start date: its lots are scaled to `run.initial_nav`, and the benchmark
    starts with the same ratio of cost to value as the book's long lots."""
    start_time = perf_counter()
    cfg = resolve_config(cfg)
    mode = cfg["run"]["start_mode"]
    if mode == "file":
        raise ValueError("Monthly data supports the cash, appreciated and aged starts only")
    if (mode == "aged") != (start_book is not None):
        raise ValueError("An aged start needs start_book, and only an aged start takes one")
    first, stop = _date_range(data, cfg)
    initial = cfg["run"]["initial_nav"]
    schedule = {}
    if cfg["tax"]["schedule_file"] is not None:
        if data.directory is None:
            raise ValueError("Tax schedule requires a dataset folder")
        schedule = read_tax_schedule(data.directory / cfg["tax"]["schedule_file"])
    view = _Prices(
        data.asset_ids,
        np.r_[data.dates, data.end_dates[-1]],
        data.close,
        np.zeros(data.n),
        schedule,
        [],
    )
    cash_start = deepcopy(cfg)
    cash_start["run"]["start_mode"] = "cash"
    ledger = Ledger(view, cash_start, first, schedule)
    ledger.cfg = cfg
    if mode == "appreciated":
        day = view.dates[first] - 800
        for i in np.flatnonzero(data.weight[first] > 0):
            price = data.close[first, i]
            shares = initial * data.weight[first, i] / price
            basis = price / (1 + cfg["run"]["embedded_gain"])
            ledger.book.add(Lot(i, shares, False, basis, day, day, 0))
        ledger.cash = 0.0
    bench_basis = initial / (1 + cfg["run"]["embedded_gain"]) if mode == "appreciated" else initial
    if mode == "aged":
        if start_book["date"] != iso_from_days(view.dates[first]):
            raise ValueError("The aged book must come from a run that ended on this start date")
        scale = initial / start_book["nav"]
        for lot in start_book["lots"]:
            ledger.book.add(replace(lot, shares=lot.shares * scale, capacity=0.0))
        ledger.cash = start_book["cash"] * scale
        longs = [lot for lot in start_book["lots"] if not lot.is_short]
        cost = sum(lot.basis * lot.shares for lot in longs)
        value = sum(lot.shares * data.close[first, lot.asset] for lot in longs)
        bench_basis = initial * cost / value
    bench = Benchmark(initial, bench_basis)
    model = FactorRiskModel(data)
    events = period_events(data)
    every = months_between_rebalances(cfg)

    multiplier, te_values, multipliers, warnings = cfg["tilt"]["strength"], [], [], []
    limit_warning = _limit_warning(data.weight[first][data.weight[first] > 0], cfg)
    if limit_warning:
        warnings.append(limit_warning)
    rows = {key: [] for key in HEADERS}
    actions, risk_rows, limit_rows, official, constituent = [], [], [], [], []
    previous = np.zeros(7)
    pre, max_loss, calibrated_on, costs = None, 0.0, None, None
    targeted = cfg["tilt"]["mode"] == "te_target"
    if targeted:
        multiplier = 1.0
    pinned = cfg["tilt"]["mode"] == "exposure"
    if pinned:
        multiplier = 0.0  # no return forecast in this mode
    signal_exposures = []

    reinvest = cfg["tax"]["savings_growth"] == "strategy"
    path, exposures, liquidation = [], [], None
    for t in range(first, stop + 1):
        month_cash = data.cash_return[t - 1] if t > first else 0.0
        if t > first:
            nav_before, saved_before = ledger.nav(t - 1), ledger.tax_account
            advance(data, cfg, ledger, t - 1, events, actions)
            if reinvest:
                # Tax saved (or paid) earns what the strategy earned over the month, as if it had
                # been put into (or taken out of) the portfolio; the trades do not change.
                ledger.tax_account += saved_before * (ledger.nav(t) / nav_before - 1)
            _benchmark_step(data, ledger, bench, t - 1)
        final = t == stop
        liquidate = final and cfg["run"]["liquidate_at_end"]
        rebalance = not final and (t - first) % every == 0
        if rebalance:
            day = iso_from_days(view.dates[t])
            if targeted and (calibrated_on is None or t - calibrated_on >= RECALIBRATE_MONTHS):
                multiplier, te, warning = calibrate(
                    data, model, cfg, view, schedule, t, multiplier, backend
                )
                calibrated_on = t
                multipliers.append(multiplier)
                te_values.append(te)
                if warning:
                    warnings.append(f"{day}: {warning}")
            nav = ledger.nav(t)
            if nav <= 0:
                raise ValueError("NAV is nonpositive")
            from_cash = t == first and mode == "cash"
            inp, universe, kappa, q = build_inputs(
                data, model, cfg, ledger, t, nav, multiplier, from_cash, tie_breaker
            )
            res = optimize_rebalance(inp, cfg, backend)
            if res.warning:
                warnings.append(f"{day}: {res.warning}")
            if not np.isfinite(res.w).all():
                raise RuntimeError("Optimizer returned invalid weights")
            target = np.zeros(data.n)
            target[universe] = res.w
            costs = np.zeros(data.n), np.zeros(data.n)
            costs[0][universe], costs[1][universe] = kappa, q
            trades, w_all, cost = execute(ledger, t, nav, target, costs=costs)
            rows["trades"].extend(trades)
            w = w_all[universe]
            for j in np.flatnonzero((np.abs(inp.w0) > 1e-9) | (np.abs(w) > 1e-9)):
                rows["weights"].append(
                    [day, data.asset_ids[universe[j]], inp.w0[j], w[j], inp.wb[j]]
                )
            te = tracking_error(inp, w)
            exposures.append(model.exposures(t, universe).T @ (w - inp.wb))
            signal_exposures.append(float(inp.exposure_signal @ (w - inp.wb)))
            if pinned:
                aim = cfg["tilt"]["exposure"]
                gap = aim - signal_exposures[-1]
                if cfg["tilt"]["exposure_bound"] == "equal":
                    gap = abs(gap)
                if gap > EXPOSURE_TOL * aim + 1e-4:
                    warnings.append(
                        f"{day}: {EXPOSURE_MISSED} ({signal_exposures[-1]:.4f} against {aim:.4f})"
                    )
            _log_rebalance(rows, warnings, day, inp, res, w, cost, te)
            limit_rows.append(_limit_row(day, inp, w))
            # Risk check: what these holdings then did against the index over the next month.
            returns = data.total_return[t]
            index_return = float(data.weight[t] @ returns)
            active = float(w_all @ returns + (1 - w_all.sum()) * data.cash_return[t] - index_return)
            if te > 0:
                risk_rows.append([day, te, active, active / (te / np.sqrt(PERIODS_PER_YEAR))])
            official.append(data.bench_total[t])
            constituent.append(index_return)
        max_loss = max(max_loss, ledger.counters.net_loss())
        if liquidate:
            before = path_row(
                ledger, bench, iso_from_days(view.dates[t]), ledger.nav(t), month_cash
            )
            path.append(before)
            bench_owed = (bench.value - bench.basis) * ledger.rates(t).lt
            pre = compute_metrics(
                rows["equity_curve"] + [_equity(ledger, bench, t, False)],
                rows["trades"],
                rows["rebalance_log"],
                ledger.counters,
                initial,
                max_loss,
                PERIODS_PER_YEAR,
            )
            trades = execute(ledger, t, ledger.nav(t), np.zeros(data.n), True, costs)[0]
            rows["trades"].extend(trades)
            bench.liquidate(ledger, t)
            max_loss = max(max_loss, ledger.counters.net_loss())
            after = path_row(ledger, bench, before[0], ledger.nav(t), 0.0)
            liquidation = liquidation_record(
                before, after, before[1], ledger.nav(t), bench, bench_owed
            )
        if rebalance or final:
            rows["tax_ledger"].append(_tax_row(ledger, t, previous))
            previous = ledger.counters.values()
        rows["equity_curve"].append(_equity(ledger, bench, t, rebalance))
        if not liquidate:
            path.append(
                path_row(ledger, bench, iso_from_days(view.dates[t]), ledger.nav(t), month_cash)
            )
        if progress:
            progress(
                (t - first + 1) / (stop - first + 1),
                f"Month {t - first + 1}/{stop - first + 1}",
            )

    last = compute_metrics(
        rows["equity_curve"],
        rows["trades"],
        rows["rebalance_log"],
        ledger.counters,
        initial,
        max_loss,
        PERIODS_PER_YEAR,
    )
    summary = _summary(
        data,
        cfg,
        rows,
        pre if pre is not None else last,
        last if pre is not None else None,
        float(np.mean(multipliers)) if multipliers else multiplier,
        float(np.mean(te_values)) if te_values else None,
        warnings,
        perf_counter() - start_time,
    )
    summary["solver_backend"] = backend
    summary["counts"]["turnover_limit_lifted"] = sum(TURNOVER_LIFTED in w for w in warnings)
    summary["counts"]["exposure_target_missed"] = sum(EXPOSURE_MISSED in w for w in warnings)
    # Active exposure of the held portfolio to the signal, in standard deviations of the signal.
    summary["signal_exposure_mean"] = float(np.mean(signal_exposures)) if signal_exposures else 0.0
    summary["signal_exposure_min"] = float(np.min(signal_exposures)) if signal_exposures else 0.0
    summary["risk_model_check"] = _risk_summary(risk_rows, official, constituent, te_limit(cfg))
    summary["limits_check"] = _limit_summary(limit_rows, cfg)
    summary["corporate_actions"] = dict(sorted(Counter(a[3] for a in actions).items()))
    monthly_path = pd.DataFrame(path, columns=PATH_COLUMNS)
    summary["after_tax_bases"] = after_tax_results(monthly_path, liquidation, initial)
    summary["liquidation"] = liquidation
    names = ["beta", *(f"industry_{k + 1}" for k in range(INDUSTRIES)), *model.styles]
    names += list(RISK_ONLY_NAMES)
    mean = np.mean(exposures, axis=0) if exposures else np.zeros(len(names))
    summary["active_exposures_mean"] = dict(zip(names, map(float, mean)))
    result = make_result(rows, summary)
    result.tables["monthly_path"] = monthly_path
    # What an aged start of a later run needs (meaningful when this run does not liquidate).
    result.final_book = {
        "date": iso_from_days(view.dates[stop]),
        "nav": ledger.nav(stop),
        "cash": ledger.cash,
        "lots": [
            replace(lot) for i in range(data.n) for lot in ledger.book.lots(i) if lot.shares > 1e-12
        ],
    }
    result.tables["corporate_actions"] = pd.DataFrame(actions, columns=ACTION_COLUMNS)
    result.tables["risk_check"] = pd.DataFrame(risk_rows, columns=RISK_COLUMNS)
    result.tables["limits_check"] = pd.DataFrame(limit_rows, columns=LIMIT_COLUMNS)
    return result
