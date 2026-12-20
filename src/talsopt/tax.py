"""Capital gain terms and deterministic lot disposal policies."""

from dataclasses import dataclass

from .dates import iso_from_days


@dataclass(frozen=True)
class Rates:
    st: float
    lt: float
    div: float


def rates_for(day, cfg, schedule):
    tax = cfg["tax"]
    if tax["schedule_file"] is not None:
        year = int(iso_from_days(day)[:4])
        if year not in schedule:
            raise ValueError(f"Tax schedule has no row for {year}")
        return Rates(*schedule[year])
    return Rates(tax["st_rate"], tax["lt_rate"], tax["div_rate"])


def is_long_term(lot, sale_day):
    return not lot.is_short and sale_day - lot.acquire_day > 365


def loss_rate(lot, day, rates, investor):
    return rates.lt if is_long_term(lot, day) or investor == "lt_only" else rates.st


def gain_per_share(lot, price):
    return lot.basis - price if lot.is_short else price - lot.basis


def lot_tax_rate(lot, price, day, rates, investor, lookback=False):
    gain = gain_per_share(lot, price)
    rate = (
        loss_rate(lot, day, rates, investor)
        if gain < 0
        else (rates.lt if is_long_term(lot, day) else rates.st)
    )
    value = rate * gain / price
    return max(value, 0) if lookback else value


def effective_policy(cfg):
    tax = cfg["tax"]
    if tax["lot_policy"] == "auto":
        return "ltfo" if tax["aversion"] > 0 else "hifo"
    return tax["lot_policy"]


def order_lots(lots, price, day, policy, rates, investor):
    if policy == "ltfo":
        key = lambda lot: (
            lot_tax_rate(lot, price, day, rates, investor),
            lot.acquire_day,
            lot.trade_day,
        )
    elif policy == "hifo":
        key = lambda lot: (
            lot.basis if lot.is_short else -lot.basis,
            lot.acquire_day,
            lot.trade_day,
        )
    else:
        key = lambda lot: (lot.acquire_day, lot.trade_day)
    return sorted(lots, key=key)
