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


def capital_rate(lot, day, rates, investor, gain, st_net=0.0):
    """Tax rate on closing this lot; `st_net` is this year's net short-term gain so far."""
    if is_long_term(lot, day):
        return rates.lt
    if investor not in ("lt_only", "limited_gains"):
        return rates.st
    # For this investor short-term items net against each other at the short-term rate,
    # and only a net short-term loss is left to offset long-term gains.
    net_loss_side = st_net < 0 if gain >= 0 else st_net <= 0
    return rates.lt if net_loss_side else rates.st


def gain_per_share(lot, price):
    return lot.basis - price if lot.is_short else price - lot.basis


def lot_tax_rate(lot, price, day, rates, investor, lookback=False, st_net=0.0):
    gain = gain_per_share(lot, price)
    value = capital_rate(lot, day, rates, investor, gain, st_net) * gain / price
    return max(value, 0) if lookback else value


def effective_policy(cfg):
    tax = cfg["tax"]
    if tax["lot_policy"] == "auto":
        return "ltfo" if tax["aversion"] > 0 else "hifo"
    return tax["lot_policy"]


def order_lots(lots, price, day, policy, rates, investor, st_net=0.0):
    if policy == "ltfo":
        key = lambda lot: (
            lot_tax_rate(lot, price, day, rates, investor, st_net=st_net),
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
