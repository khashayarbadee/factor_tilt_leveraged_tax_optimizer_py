"""Made-up monthly data with index changes, mergers, spin-offs and special payments."""

from pathlib import Path

import numpy as np
import pandas as pd

from .dates import days_from_iso, iso_from_days, weekday
from .monthly_data import EVENTS, MARKET, RETURNS, STOCKS

SCORES = ("value", "momentum", "quality", "lowvol")
ACTIONS = ("cash_takeover", "stock_merger", "cash_and_stock", "failure", "spin_off", "index_change")


def _next_weekday(day):
    while weekday(day) >= 5:
        day += 1
    return day


def _month_start(index):
    year, month = 2000 + index // 12, index % 12 + 1
    return _next_weekday(days_from_iso(f"{year}-{month:02d}-01"))


def monthly_frames(stocks=120, months=60, seed=42):
    """The four tables as data frames, keyed by file name."""
    if stocks < 30 or months < 3:
        raise ValueError("Need at least 30 stocks and 3 months")
    rng = np.random.default_rng(seed)
    firms = []

    def new_firm(price=None, status="member", sector=None):
        firms.append(
            {
                "id": str(10001 + len(firms)),
                "status": status,
                "price": float(price if price is not None else rng.uniform(15, 150)),
                "shares": float(rng.lognormal(19, 0.8)),
                "sector": int(rng.integers(12)) if sector is None else sector,
                "beta": float(rng.uniform(0.6, 1.4)),
                "idio": float(rng.uniform(0.18, 0.4)),
                "scores": rng.normal(size=len(SCORES)),
                "spread": float(rng.uniform(1, 8)),
                "gone": False,
            }
        )
        return firms[-1]

    for k in range(stocks):
        new_firm(sector=k % 12)

    stock_rows, return_rows, event_rows, market_rows = [], [], [], []
    joiners = 0
    for t in range(months):
        start, end = _month_start(t), _month_start(t + 1)
        date, period_end = iso_from_days(start), iso_from_days(end)
        middle = iso_from_days(_next_weekday(start + 14))
        for _ in range(joiners):
            new_firm()
        joiners = 0
        listed = [f for f in firms if not f["gone"]]
        members = [f for f in listed if f["status"] == "member"]
        total_cap = sum(f["price"] * f["shares"] for f in members)
        for f in listed:
            member = f["status"] == "member"
            cap = f["price"] * f["shares"]
            stock_rows.append(
                {
                    "date": date,
                    "signal_date": iso_from_days(start - 1),
                    "asset_id": f["id"],
                    "ticker": f"S{f['id']}",
                    "status": f["status"],
                    "in_index": int(member),
                    "index_weight": cap / total_cap if member else 0.0,
                    "tradeable": 1,
                    "close": f["price"],
                    "sector": f["sector"],
                    "beta": f["beta"],
                    "idio_vol_annual": f["idio"],
                    "market_cap_usd": cap,
                    "adv_usd": cap * 0.004,
                    "half_spread_bps": f["spread"],
                    "borrow_fee_annual": 0.01,
                    **{
                        f"score_{name}": f["scores"][k] if member else np.nan
                        for k, name in enumerate(SCORES)
                    },
                }
            )

        cash_return = 0.02 * (end - start) / 365
        market = rng.normal(0.006, 0.04)
        industry = rng.normal(0, 0.02, 12)
        premium = rng.normal(0.001, 0.006, len(SCORES))
        monthly = {
            f["id"]: float(
                np.clip(
                    cash_return
                    + f["beta"] * market
                    + industry[f["sector"]]
                    + premium @ f["scores"]
                    + f["idio"] / np.sqrt(12) * rng.standard_normal(),
                    -0.6,
                    1.0,
                )
            )
            for f in listed
        }

        action = ACTIONS[(t // 2) % len(ACTIONS)] if t % 2 == 1 else None
        chosen, partner = None, None
        if action:
            pick = rng.choice(len(members), 2, replace=False)
            chosen, partner = members[pick[0]], members[pick[1]]

        weights = {f["id"]: f["price"] * f["shares"] / total_cap for f in members}
        start_price = {f["id"]: f["price"] for f in listed}
        official = dividends_paid = 0.0
        for f in listed:
            price, total = f["price"], monthly[f["id"]]
            row = {
                "date": date,
                "period_end": period_end,
                "asset_id": f["id"],
                "close": price,
                "dividend": 0.0,
                "return_of_capital": 0.0,
                "other_cash": 0.0,
                "distributed_value": 0.0,
                "exit": False,
                "exit_date": "",
                "exit_type": "",
            }

            # No payments for the two merger parties, so the share ratio can be set exactly.
            quiet = f is not chosen and f is not partner

            def event(kind, key=(middle, f["id"]), **fields):
                event_rows.append({"date": key[0], "asset_id": key[1], "event": kind, **fields})

            if quiet and t % 3 == int(f["id"]) % 3:
                row["dividend"] = 0.005 * price
                event("dividend", tax_code="D", cash_per_share=row["dividend"])
            if quiet and int(f["id"]) % 41 == 7 and t % 12 == 4:
                row["return_of_capital"] = 0.01 * price
                event("return_of_capital", tax_code="R", cash_per_share=row["return_of_capital"])
            if quiet and int(f["id"]) % 37 == 5 and t % 12 == 9:
                row["other_cash"] = 0.02 * price
                event("other_cash", tax_code="C", cash_per_share=row["other_cash"])
            end_value = price * (1 + total) - sum(
                row[c] for c in ("dividend", "return_of_capital", "other_cash")
            )
            if f is chosen and action == "spin_off":
                value, ratio = 0.2 * price, 0.5
                child = new_firm(value / ratio, "received", f["sector"])
                row["distributed_value"] = value
                end_value -= value
                event(
                    "spin_off",
                    value_per_share=value,
                    shares_ratio=ratio,
                    new_asset_id=child["id"],
                    child_cost_share=0.2,
                )
            elif f is chosen and action in ("cash_takeover", "stock_merger", "cash_and_stock"):
                end_value = price * (1 + abs(total) + 0.1)
                row.update(exit=True, exit_date=middle)
                cash = {"cash_takeover": 1.0, "stock_merger": 0.0, "cash_and_stock": 0.3}[action]
                terms = {"cash_per_share": cash * end_value, "exit_value": end_value}
                if cash < 1:
                    stock = end_value - cash * end_value
                    next_price = start_price[partner["id"]] * (1 + monthly[partner["id"]])
                    terms.update(
                        value_per_share=stock,
                        shares_ratio=stock / next_price,
                        new_asset_id=partner["id"],
                    )
                row["exit_type"] = "stock_for_stock" if action == "stock_merger" else action
                event("delisting", **terms)
                f["gone"] = True
                joiners += 1
            elif f is chosen and action == "failure":
                end_value = price * 0.3
                row.update(exit=True, exit_date=middle, exit_type="dropped_for_cause")
                event("delisting", exit_value=end_value)
                f["gone"] = True
                joiners += 1
            row["end_value"] = end_value
            row["return_total"] = (
                end_value
                + row["dividend"]
                + row["return_of_capital"]
                + row["other_cash"]
                + row["distributed_value"]
            ) / price - 1
            official += weights.get(f["id"], 0.0) * row["return_total"]
            dividends_paid += weights.get(f["id"], 0.0) * row["dividend"] / price
            return_rows.append(row)
            f["price"] = max(end_value, 0.5)
            f["scores"] = 0.9 * f["scores"] + np.sqrt(1 - 0.81) * rng.standard_normal(len(SCORES))
        if action == "index_change" and not chosen["gone"]:
            chosen["status"] = "former_member"
            joiners += 1
        market_rows.append(
            {
                "date": date,
                "period_end": period_end,
                "sp500_total_return": official,
                "sp500_price_return": official - dividends_paid,
                "cash_return": cash_return,
            }
        )

    events = pd.DataFrame(
        event_rows,
        columns=[
            "date",
            "asset_id",
            "event",
            "tax_code",
            "cash_per_share",
            "value_per_share",
            "shares_ratio",
            "new_asset_id",
            "child_cost_share",
            "exit_value",
        ],
    )
    return {
        STOCKS: pd.DataFrame(stock_rows),
        RETURNS: pd.DataFrame(return_rows),
        EVENTS: events,
        MARKET: pd.DataFrame(market_rows),
    }


def write_monthly_data(directory, stocks=120, months=60, seed=42):
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    for name, frame in monthly_frames(stocks, months, seed).items():
        frame.to_csv(root / name, index=False, float_format="%.12g", lineterminator="\n")
    return root
