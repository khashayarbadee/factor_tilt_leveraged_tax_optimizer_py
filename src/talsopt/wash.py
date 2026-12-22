"""Calendar-day, share-matched wash-sale adjustments for the research model."""

from dataclasses import dataclass


@dataclass
class LossRecord:
    asset: int
    is_short: bool
    sale_day: int
    shares_unmatched: float
    loss_per_share: float
    hold_days: int
    was_lt: bool


def avoids_wash_sales(cfg):
    """Whether the optimizer steers around wash sales. The ledger applies the rule to every trade anyway."""
    tax = cfg["tax"]
    if not tax["wash_sale"]:
        return False
    return tax["wash_sale_avoidance"] == "always" or tax["aversion"] > 0


def optimizer_flags(ledger, asset, day):
    if not avoids_wash_sales(ledger.cfg):
        return False, False, False, False
    window = ledger.cfg["tax"]["wash_window_days"]
    blocked = [False, False]
    for record in ledger.loss_records:
        if (
            record.asset == asset
            and day - record.sale_day <= window
            and record.shares_unmatched > 1e-10
        ):
            blocked[int(record.is_short)] = True
    lots = ledger.book.lots(asset)
    add = blocked[int(lots[0].is_short)] if lots else False
    lookback = any(lot.capacity > 1e-10 and day - lot.trade_day <= window for lot in lots)
    return add, blocked[0], blocked[1], lookback


def wash_on_close(ledger, lot, quantity, loss, day, was_lt):
    if not ledger.cfg["tax"]["wash_sale"]:
        return quantity
    W = ledger.cfg["tax"]["wash_window_days"]
    remaining = quantity
    candidates = sorted(
        (
            other
            for other in ledger.book.lots(lot.asset)
            if other is not lot
            and other.is_short == lot.is_short
            and other.capacity > 0
            and 0 < day - other.trade_day <= W
        ),
        key=lambda x: x.trade_day,
    )
    holding = day - lot.acquire_day
    for other in candidates:
        matched = min(remaining, other.capacity, other.shares)
        if matched <= 1e-10:
            continue
        ledger.book.split_replacement(other, matched, loss, holding)
        ledger.counters.wash += matched * loss
        remaining -= matched
    if remaining > 1e-10:
        ledger.loss_records.append(
            LossRecord(lot.asset, lot.is_short, day, remaining, loss, holding, was_lt)
        )
    return remaining


def wash_on_open(ledger, lot, day):
    if not ledger.cfg["tax"]["wash_sale"]:
        return
    W = ledger.cfg["tax"]["wash_window_days"]
    ledger.loss_records[:] = [
        r for r in ledger.loss_records if day - r.sale_day <= W and r.shares_unmatched > 1e-10
    ]
    for record in ledger.loss_records:
        if record.asset != lot.asset or record.is_short != lot.is_short:
            continue
        matched = min(lot.capacity, record.shares_unmatched)
        if matched <= 1e-10:
            continue
        ledger.book.split_replacement(lot, matched, record.loss_per_share, record.hold_days)
        record.shares_unmatched -= matched
        loss = matched * record.loss_per_share
        if record.was_lt:
            ledger.counters.lt_loss -= loss
        else:
            ledger.counters.st_loss -= loss
        ledger.counters.book_side(record.is_short, record.was_lt, -loss, "loss")
        tax = ledger.capital_tax_on(loss, record.was_lt, record.sale_day)
        ledger.tax_account -= tax
        ledger.counters.book_capital_tax(tax, record.was_lt)
        ledger.counters.wash += loss
    ledger.loss_records[:] = [r for r in ledger.loss_records if r.shares_unmatched > 1e-10]
