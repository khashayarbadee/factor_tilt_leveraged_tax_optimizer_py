"""What mergers, spin-offs and special payments do to tax lots and cash.

Amounts are per split-adjusted share. A short position pays what a long position receives.
These are research approximations of US federal rules, not tax advice.
"""

from .lots import Lot
from .tax import gain_per_share, is_long_term

# A cash-and-stock merger counts as tax-free for the stock part when stock is at least this share
# of the price (the "continuity of interest" rule of thumb).
MIN_STOCK_SHARE = 0.4


def reduce_basis(ledger, asset, amount, day):
    """Return of capital: lowers the cost basis. Anything beyond the basis is a gain."""
    ledger.cash += ledger.book.position_shares(asset) * amount
    for lot in ledger.book.lots(asset):
        if lot.is_short:
            lot.basis -= amount
            continue
        excess = max(0.0, amount - lot.basis)
        lot.basis = max(0.0, lot.basis - amount)
        if excess > 0:
            ledger.realize(excess * lot.shares, is_long_term(lot, day), day, lot.is_short)


def capital_gain_distribution(ledger, asset, amount, day):
    """A distribution taxed as a long-term gain. The short side's payment is a short-term loss."""
    ledger.cash += ledger.book.position_shares(asset) * amount
    for lot in ledger.book.lots(asset):
        gain = (-amount if lot.is_short else amount) * lot.shares
        ledger.realize(gain, not lot.is_short, day, lot.is_short)


def cash_with_stock_kept(ledger, asset, amount, price_after, day):
    """Cash paid while the stock continues: a gain up to the cash, the rest lowers the basis."""
    ledger.cash += ledger.book.position_shares(asset) * amount
    for lot in ledger.book.lots(asset):
        if lot.is_short:
            lot.basis -= amount
            continue
        gain = min(max(price_after + amount - lot.basis, 0.0), amount)
        lot.basis = lot.basis - amount + gain
        if gain > 0:
            ledger.realize(gain * lot.shares, is_long_term(lot, day), day, lot.is_short)


def _can_receive(ledger, source, target):
    old, new = ledger.book.lots(source), ledger.book.lots(target)
    return not old or not new or old[0].is_short == new[0].is_short


def spin_off(ledger, asset, child, ratio, cost_share, value, day):
    """New shares handed to holders. Part of the old cost and the holding period move with them.

    Without prices for the new security (child < 0), or when the account already holds it on the
    other side, the holder is treated as selling it at once for its value.
    """
    cost_share = min(max(cost_share, 0.0), 1.0)
    if child >= 0 and ratio > 0 and _can_receive(ledger, asset, child):
        for lot in list(ledger.book.lots(asset)):
            shares = lot.shares * ratio
            basis = lot.basis * lot.shares * cost_share / shares
            ledger.book.add(Lot(child, shares, lot.is_short, basis, lot.acquire_day, day, 0))
            lot.basis *= 1 - cost_share
        return
    ledger.cash += ledger.book.position_shares(asset) * value
    for lot in ledger.book.lots(asset):
        gain = (value - lot.basis * cost_share) * lot.shares
        ledger.realize(-gain if lot.is_short else gain, is_long_term(lot, day), day, lot.is_short)
        lot.basis *= 1 - cost_share


def _exchange(ledger, old, new, ratio):
    """Old lots become lots of the new stock with the same total cost and holding period."""
    for lot in ledger.book.lots(old):
        ledger.book.add(
            Lot(
                new,
                lot.shares * ratio,
                lot.is_short,
                lot.basis / ratio,
                lot.acquire_day,
                lot.trade_day,
                0,
            )
        )
    ledger.book.by_asset[old] = []


def merger(ledger, asset, new, ratio, cash, stock_value, price, t, day):
    """The stock is replaced by shares of another company, with or without cash.

    `price` is the whole value per old share, `cash` and `stock_value` its two parts. Returns the
    name of the tax treatment used.
    """
    held = ledger.book.position_shares(asset)
    if new < 0 or ratio <= 0 or not _can_receive(ledger, asset, new):
        ledger.close_position(asset, abs(held), t, price=price, day=day)
        return "sold"
    if cash <= 1e-9:
        _exchange(ledger, asset, new, ratio)
        return "tax_free_exchange"
    if stock_value / (cash + stock_value) >= MIN_STOCK_SHARE:
        ledger.cash += held * cash
        for lot in ledger.book.lots(asset):
            if lot.is_short:
                lot.basis -= cash
                continue
            # A gain is taxed up to the cash received; a loss waits.
            gain = min(max(price - lot.basis, 0.0), cash)
            lot.basis = lot.basis - cash + gain
            if gain > 0:
                ledger.realize(gain * lot.shares, is_long_term(lot, day), day, lot.is_short)
        _exchange(ledger, asset, new, ratio)
        return "exchange_with_cash"
    # Mostly cash: the old shares are sold and the new ones count as bought at their value.
    ledger.close_position(asset, abs(held), t, price=price, day=day)
    shares, basis = held * ratio, stock_value / ratio
    ledger.book.add(Lot(new, abs(shares), shares < 0, basis, day, day, 0))
    ledger.cash -= shares * basis
    return "sold_and_rebought"


def unrealized_gain(ledger, asset, price):
    return sum(gain_per_share(lot, price) * lot.shares for lot in ledger.book.lots(asset))
