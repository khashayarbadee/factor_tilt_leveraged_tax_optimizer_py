"""Point-in-time monthly data with a changing stock list.

A folder holds four files. All amounts are per split-adjusted share, so splits need no action.

stocks_known_at_each_rebalance.csv   one row per rebalance date and stock: everything known when trading
stock_returns_until_next_rebalance.csv   what then happened until the next rebalance date
dividends_splits_mergers_delistings.csv  the events behind those returns
market_returns_rates_vix.csv         benchmark return and cash return of each period
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .dates import days_from_iso
from .schema import DatasetError

STOCKS = "stocks_known_at_each_rebalance.csv"
RETURNS = "stock_returns_until_next_rebalance.csv"
EVENTS = "dividends_splits_mergers_delistings.csv"
MARKET = "market_returns_rates_vix.csv"

STOCK_NUMBERS = [
    "index_weight",
    "close",
    "sector",
    "beta",
    "idio_vol_annual",
    "market_cap_usd",
    "adv_usd",
    "half_spread_bps",
    "borrow_fee_annual",
]
STOCK_COLUMNS = ["date", "asset_id", "in_index", "tradeable", *STOCK_NUMBERS]
RETURN_NUMBERS = [
    "end_value",
    "return_total",
    "dividend",
    "return_of_capital",
    "other_cash",
    "distributed_value",
]
RETURN_COLUMNS = ["date", "period_end", "asset_id", "exit_date", "exit_type", *RETURN_NUMBERS]
EVENT_NUMBERS = [
    "cash_per_share",
    "value_per_share",
    "shares_ratio",
    "child_cost_share",
    "exit_value",
]
EVENT_COLUMNS = ["date", "asset_id", "event", "tax_code", "new_asset_id", *EVENT_NUMBERS]
MARKET_COLUMNS = [
    "date",
    "period_end",
    "sp500_total_return",
    "sp500_price_return",
    "cash_return",
]
# Events that move money or shares. Dividends and return of capital come from the returns file,
# and merger cash is already part of a leaving stock's end value.
KEPT_EVENTS = ("spin_off", "securities_distribution", "other_cash", "delisting")


@dataclass(frozen=True)
class Event:
    asset: int
    day: int
    event: str
    tax_code: str
    cash: float
    value: float
    ratio: float
    new_asset: int  # -1 when no security is received or it has no prices
    cost_share: float


@dataclass
class MonthlyData:
    directory: Path | None
    dates: np.ndarray  # T rebalance dates, days since 1970-01-01
    end_dates: np.ndarray  # T period ends
    asset_ids: list[str]
    signal_names: list[str]
    listed: np.ndarray  # T x N: the stock has a row on that date
    member: np.ndarray
    tradeable: np.ndarray
    close: np.ndarray  # (T + 1) x N, never blank; the last row is the value at the final period end
    weight: np.ndarray  # T x N benchmark weight
    sector: np.ndarray  # T x N, 0 to 11
    beta: np.ndarray
    idio_vol: np.ndarray
    market_cap: np.ndarray
    adv_usd: np.ndarray
    half_spread_bps: np.ndarray
    borrow_fee: np.ndarray
    scores: np.ndarray  # T x N x factor, NaN where not available
    has_return: np.ndarray  # T x N
    total_return: np.ndarray
    dividend: np.ndarray
    return_of_capital: np.ndarray
    distributed_value: np.ndarray
    end_value: np.ndarray
    exit_type: dict  # (t, asset) -> text
    exit_day: dict
    events: dict  # (t, asset) -> list of Event, for spin-offs, distributions and other cash
    merger_terms: dict  # (asset, day) -> Event describing what a leaving stock is exchanged for
    bench_total: np.ndarray
    bench_price: np.ndarray
    cash_return: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def T(self):
        return len(self.dates)

    @property
    def n(self):
        return len(self.asset_ids)


def is_monthly_folder(directory):
    return (Path(directory) / STOCKS).is_file()


def _read(path, required, extra=""):
    if not path.is_file():
        raise DatasetError(f"Missing file: {path.name}")
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in required if c not in header]
    if missing:
        raise DatasetError(f"{path.name}: missing columns {', '.join(missing)}")
    wanted = list(required) + [c for c in header if extra and c.startswith(extra)]
    return pd.read_csv(path, usecols=wanted, low_memory=False, dtype={"asset_id": str})


def _days(column):
    lookup = {value: days_from_iso(value) for value in column.unique()}
    return column.map(lookup).to_numpy(dtype=int)


def _fill_across(values, rows_wanted, default):
    """Fill blanks with the median of that date's other stocks."""
    for t in range(len(values)):
        wanted = rows_wanted[t] & ~np.isfinite(values[t])
        if wanted.any():
            known = values[t][rows_wanted[t] & np.isfinite(values[t])]
            values[t][wanted] = np.median(known) if len(known) else default
    values[~np.isfinite(values)] = default


def load_monthly_data(directory) -> MonthlyData:
    path = Path(directory)
    stocks = _read(path / STOCKS, STOCK_COLUMNS, "score_")
    returns = _read(path / RETURNS, RETURN_COLUMNS)
    events = _read(path / EVENTS, EVENT_COLUMNS)
    market = _read(path / MARKET, MARKET_COLUMNS).sort_values("date")
    # A listed name with no security behind it cannot be traded or held.
    nameless = stocks["asset_id"].isna()
    if (stocks.loc[nameless, "index_weight"].fillna(0) > 0).any():
        raise DatasetError(f"{STOCKS}: a stock with benchmark weight has no asset_id")
    stocks = stocks[~nameless]
    for name, frame in ((STOCKS, stocks), (RETURNS, returns)):
        if frame.duplicated(["date", "asset_id"]).any():
            raise DatasetError(f"{name}: more than one row for a date and stock")

    market_days = _days(market["date"])
    dates = np.unique(_days(stocks["date"]))
    T = len(dates)
    if T < 2 or not np.array_equal(market_days, dates):
        raise DatasetError("The market file needs exactly one row per rebalance date")
    end_dates = _days(market["period_end"])
    ids = sorted(set(stocks["asset_id"]) | set(returns["asset_id"]))
    N = len(ids)
    column = {asset: i for i, asset in enumerate(ids)}

    def positions(frame):
        t = np.searchsorted(dates, _days(frame["date"]))
        if np.any(t >= T) or np.any(dates[np.minimum(t, T - 1)] != _days(frame["date"])):
            raise DatasetError("A file has a date that is not a rebalance date")
        return t, frame["asset_id"].map(column).to_numpy()

    def panel(t, i, values, blank):
        out = np.full((T, N), blank)
        out[t, i] = values
        return out

    t, i = positions(stocks)
    listed = panel(t, i, True, False)
    number = {c: panel(t, i, stocks[c].to_numpy(dtype=float), np.nan) for c in STOCK_NUMBERS}
    member = panel(t, i, stocks["in_index"].to_numpy(dtype=bool), False)
    tradeable = panel(t, i, stocks["tradeable"].to_numpy(dtype=bool), False)
    score_columns = [c for c in stocks.columns if c.startswith("score_")]
    if not score_columns:
        raise DatasetError(f"{STOCKS}: no score_ columns")
    scores = np.full((T, N, len(score_columns)), np.nan)
    for k, name in enumerate(score_columns):
        scores[t, i, k] = stocks[name].to_numpy(dtype=float)

    rt, ri = positions(returns)
    has_return = panel(rt, ri, True, False)
    result = {
        c: panel(rt, ri, returns[c].to_numpy(dtype=float), np.nan if c == "end_value" else 0.0)
        for c in RETURN_NUMBERS
    }
    for c in ("return_total", "dividend", "return_of_capital", "other_cash"):
        result[c] = np.nan_to_num(result[c])
    exits = returns.assign(t=rt, i=ri)[returns["exit_type"].notna().to_numpy()]
    exit_type = {(a, b): str(v) for a, b, v in zip(exits["t"], exits["i"], exits["exit_type"])}
    exit_day = {
        (a, b): days_from_iso(v) if isinstance(v, str) else int(end_dates[a])
        for a, b, v in zip(exits["t"], exits["i"], exits["exit_date"])
    }

    events = events[events["event"].isin(KEPT_EVENTS) & events["asset_id"].isin(column)]
    by_period, merger_terms = {}, {}
    if len(events):
        days = _days(events["date"])
        # An event on a rebalance date is already in that day's price: it closes the period before.
        period = np.searchsorted(dates, days, side="left") - 1
        for k, row in enumerate(events.itertuples(index=False)):
            if row.event != "delisting" and (period[k] < 0 or days[k] > end_dates[period[k]]):
                continue
            new = row.new_asset_id
            if isinstance(new, (int, float)) and np.isfinite(new):
                new = str(int(new))
            item = Event(
                column[row.asset_id],
                int(days[k]),
                row.event,
                row.tax_code if isinstance(row.tax_code, str) else "",
                float(np.nan_to_num(row.cash_per_share)),
                float(np.nan_to_num(row.value_per_share)),
                float(np.nan_to_num(row.shares_ratio)),
                column.get(new, -1) if isinstance(new, str) else -1,
                float(np.nan_to_num(row.child_cost_share)),
            )
            if item.event == "delisting":
                merger_terms[(item.asset, item.day)] = item
            else:
                by_period.setdefault((int(period[k]), item.asset), []).append(item)

    # Fill the blanks that the trading rules need, using only that date or earlier ones.
    spread = pd.DataFrame(number["half_spread_bps"]).ffill().to_numpy().copy()
    spread[~listed] = np.nan
    _fill_across(spread, listed, 10.0)
    _fill_across(number["idio_vol_annual"], listed, 0.35)
    _fill_across(number["adv_usd"], listed, 1e7)
    _fill_across(number["market_cap_usd"], listed, 1e9)
    beta = number["beta"]
    beta[~np.isfinite(beta)] = 1.0
    sector = np.nan_to_num(number["sector"], nan=11).astype(int)

    # A price for every date and stock: the day's close, else the last value seen.
    close = np.full((T + 1, N), np.nan)
    day_close = np.where(listed, number["close"], np.nan)
    last = np.full(N, np.nan)
    for step in range(T + 1):
        today = day_close[step] if step < T else np.full(N, np.nan)
        if step:
            ended = np.where(has_return[step - 1], result["end_value"][step - 1], np.nan)
            last = np.where(np.isfinite(ended), ended, last)
        last = np.where(np.isfinite(today), today, last)
        close[step] = last
    close = np.where(np.isfinite(close) & (close > 0), close, 1.0)

    weight = np.where(member & tradeable, np.nan_to_num(number["index_weight"]), 0.0)
    total = weight.sum(axis=1, keepdims=True)
    if np.any(total <= 0):
        raise DatasetError("A rebalance date has no benchmark members")

    return MonthlyData(
        path,
        dates,
        end_dates,
        ids,
        [c[len("score_") :] for c in score_columns],
        listed,
        member,
        tradeable & np.isfinite(number["close"]),
        close,
        weight / total,
        sector,
        beta,
        number["idio_vol_annual"],
        number["market_cap_usd"],
        number["adv_usd"],
        spread,
        np.nan_to_num(number["borrow_fee_annual"]),
        scores,
        has_return,
        result["return_total"],
        result["dividend"],
        result["return_of_capital"],
        result["distributed_value"],
        result["end_value"],
        exit_type,
        exit_day,
        by_period,
        merger_terms,
        market["sp500_total_return"].to_numpy(dtype=float),
        market["sp500_price_return"].to_numpy(dtype=float),
        market["cash_return"].to_numpy(dtype=float),
        {"preset": "monthly", "seed": None},
    )
