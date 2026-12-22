"""Daily cash, tax-lot and wash-sale accounting."""

from dataclasses import dataclass, field

import numpy as np

from .dates import days_from_iso, iso_from_days
from .lots import Lot, LotBook
from .model import benchmark_weights, borrow_vector
from .tax import effective_policy, gain_per_share, is_long_term, order_lots, rates_for
from .wash import wash_on_close, wash_on_open


@dataclass
class Counters:
    st_gain: float = 0.0
    lt_gain: float = 0.0
    st_loss: float = 0.0
    lt_loss: float = 0.0
    wash: float = 0.0
    capital_tax: float = 0.0
    dividend_tax: float = 0.0
    trading_cost: float = 0.0
    borrow_cost: float = 0.0
    capital_tax_st: float = 0.0  # the part of capital_tax from short-term items
    capital_tax_lt: float = 0.0  # and from long-term items
    # Realized gains and losses (both positive) by side and holding period, e.g. "short_st_loss".
    by_side: dict = field(default_factory=dict)

    def book_side(self, short, long_term, amount, kind):
        key = f"{'short' if short else 'long'}_{'lt' if long_term else 'st'}_{kind}"
        self.by_side[key] = self.by_side.get(key, 0.0) + amount

    def book_capital_tax(self, tax, long_term):
        self.capital_tax += tax
        if long_term:
            self.capital_tax_lt += tax
        else:
            self.capital_tax_st += tax

    def values(self):
        return np.array(
            [
                self.st_gain,
                self.lt_gain,
                self.st_loss,
                self.lt_loss,
                self.wash,
                self.capital_tax,
                self.dividend_tax,
            ]
        )

    def net_loss(self):
        return self.st_loss + self.lt_loss - self.st_gain - self.lt_gain


class Ledger:
    def __init__(self, ds, cfg, first=0, schedule=None):
        self.ds, self.cfg = ds, cfg
        self.schedule = ds.tax_schedule if schedule is None else schedule
        self.cash = float(cfg["run"]["initial_nav"])
        self.tax_account = 0.0
        self.book = LotBook(ds.n)
        self.loss_records = []
        self.counters = Counters()
        self.st_net = {}  # calendar year -> net short-term gain, kept for lt_only investors
        # limited_gains investor: calendar year -> [net short-term, net long-term] realized in it
        self.year_net = {}
        self.first_year = self.last_year = int(iso_from_days(ds.dates[first])[:4])
        mode, day = cfg["run"]["start_mode"], ds.dates[first]
        if mode == "appreciated":
            for i, dollars in enumerate(self.cash * benchmark_weights(ds, first)):
                price = ds.close[first, i]
                self.book.add(
                    Lot(
                        i,
                        dollars / price,
                        False,
                        price / (1 + cfg["run"]["embedded_gain"]),
                        day - 800,
                        day - 800,
                        0,
                    )
                )
            self.cash = 0.0
        elif mode == "file":
            if not ds.lots_init:
                raise ValueError("File start requires lots_init.csv")
            for lot in ds.lots_init:
                if lot.acquire_day > day:
                    raise ValueError("Initial lot acquisition is after start date")
                self.book.add(
                    Lot(
                        lot.asset,
                        abs(lot.shares),
                        lot.shares < 0,
                        lot.basis,
                        lot.acquire_day,
                        lot.acquire_day,
                        0,
                    )
                )
            self.cash -= float(self.positions() @ ds.close[first])
        self.borrow = borrow_vector(ds, cfg)

    def positions(self):
        return np.array([self.book.position_shares(i) for i in range(self.ds.n)])

    def nav(self, t):
        return float(self.cash + self.positions() @ self.ds.close[t])

    def rates(self, t):
        return rates_for(self.ds.dates[t], self.cfg, self.schedule)

    def short_term_net(self, day):
        return self.st_net.get(int(iso_from_days(day)[:4]), 0.0)

    def capital_tax_on(self, gain, long_term, day):
        """Tax change from a gain realized on `day` (negative for a loss).

        A wash sale that reverses an earlier loss passes it back as a gain dated at that sale.
        """
        if self.cfg["tax"]["investor_type"] == "limited_gains":
            return self._limited_gains_tax(gain, long_term, day)
        rates = rates_for(day, self.cfg, self.schedule)
        if long_term:
            return rates.lt * gain
        if self.cfg["tax"]["investor_type"] != "lt_only":
            return rates.st * gain

        def year_tax(net):  # a net gain is short-term; a net loss offsets long-term gains
            return rates.st * max(net, 0.0) + rates.lt * min(net, 0.0)

        year = int(iso_from_days(day)[:4])
        before = self.st_net.get(year, 0.0)
        self.st_net[year] = before + gain
        return year_tax(before + gain) - year_tax(before)

    def _limited_gains_tax(self, gain, long_term, day):
        """Change in all years' tax from one item, for an investor with limited outside gains.

        Each tax year the investor has outside long-term gains of `outside_gains_annual` times the
        starting value. The year's items net short against short and long against long, then across;
        a net loss offsets the outside gains, and what is left is carried forward, keeping its
        character. The tax booked is the change in (tax with the portfolio - tax on the outside gains
        alone), summed over every year so far, so a carried loss counts in the years it is used.
        """
        year = int(iso_from_days(day)[:4])
        before = self._limited_gains_total()
        items = self.year_net.setdefault(year, [0.0, 0.0])
        items[1 if long_term else 0] += gain
        if not long_term:
            self.st_net[year] = items[0]  # the optimizer values losses as for an lt_only investor
        self.last_year = max(self.last_year, year)
        return self._limited_gains_total() - before

    def _limited_gains_total(self):
        outside = self.cfg["tax"]["outside_gains_annual"] * self.cfg["run"]["initial_nav"]
        total = carry_st = carry_lt = 0.0
        for year in range(self.first_year, self.last_year + 1):
            rates = rates_for(days_from_iso(f"{year}-07-01"), self.cfg, self.schedule)
            st, lt = self.year_net.get(year, (0.0, 0.0))
            s, g = st + carry_st, lt + carry_lt + outside
            if s >= 0 and g >= 0:
                tax, carry_st, carry_lt = rates.st * s + rates.lt * g, 0.0, 0.0
            elif s < 0 and g >= 0:  # a short-term loss nets against long-term gains
                tax, carry_st, carry_lt = rates.lt * max(s + g, 0.0), min(s + g, 0.0), 0.0
            elif s >= 0:  # a long-term loss nets against short-term gains
                tax, carry_st, carry_lt = rates.st * max(s + g, 0.0), 0.0, min(s + g, 0.0)
            else:
                tax, carry_st, carry_lt = 0.0, s, g
            total += tax - rates.lt * outside
        return total

    def accrue_interest_and_borrow(self, t):
        c = self.cfg["costs"]
        rate = c["cash_rate_annual"]
        self.cash += (
            self.cash * (rate + (c["financing_spread_annual"] if self.cash < 0 else 0)) / 252
        )
        self.tax_account += self.tax_account * rate / 252
        cost = float(self.borrow @ (np.maximum(-self.positions(), 0) * self.ds.close[t - 1])) / 252
        self.cash -= cost
        self.counters.borrow_cost += cost

    def apply_dividends(self, t):
        self.receive_dividends(self.positions() * self.ds.dividend[t], self.ds.dates[t])

    def receive_dividends(self, paid, day):
        self.cash += float(paid.sum())
        rates = rates_for(day, self.cfg, self.schedule)
        tax = float(np.maximum(paid, 0).sum() * rates.div)
        if self.cfg["tax"]["deduct_short_dividends"]:
            tax += float(np.minimum(paid, 0).sum() * rates.st)
        self.tax_account -= tax
        self.counters.dividend_tax += tax

    def realize(self, gain, long_term, day, short=False):
        """Book a realized gain (negative for a loss) and its tax; `short` names the side it came from."""
        counters = self.counters
        counters.book_side(short, long_term, abs(gain), "gain" if gain >= 0 else "loss")
        if gain >= 0:
            if long_term:
                counters.lt_gain += gain
            else:
                counters.st_gain += gain
        elif long_term:
            counters.lt_loss -= gain
        else:
            counters.st_loss -= gain
        tax = self.capital_tax_on(gain, long_term, day)
        self.tax_account -= tax
        counters.book_capital_tax(tax, long_term)

    def close_position(self, asset, quantity, t, price=None, day=None):
        """Close up to `quantity` shares, at the date's close unless a price and day are given."""
        price = self.ds.close[t, asset] if price is None else price
        day = self.ds.dates[t] if day is None else day
        rates = rates_for(day, self.cfg, self.schedule)
        policy, investor = effective_policy(self.cfg), self.cfg["tax"]["investor_type"]
        held = abs(self.book.position_shares(asset))
        remaining = min(held, max(0, quantity))
        everything = remaining >= held  # close every lot in full, free of rounding residue
        # Allocate the entire disposition before matching replacement shares.
        # Quantities being disposed of cannot become replacements for one another.
        disposals = []
        st_net = self.short_term_net(day)
        for lot in order_lots(self.book.lots(asset), price, day, policy, rates, investor, st_net):
            if remaining <= 1e-10 and not everything:
                break
            closed = lot.shares if everything else min(remaining, lot.shares)
            disposals.append((lot, closed))
            lot.shares -= closed
            lot.capacity = min(lot.capacity, lot.shares)
            remaining -= closed
        self.book.remove_empty(asset)
        for lot, closed in disposals:
            gain = gain_per_share(lot, price)
            lt = is_long_term(lot, day)
            if gain < 0:  # only the part not caught by the wash-sale rule
                self.realize(
                    gain * wash_on_close(self, lot, closed, -gain, day, lt), lt, day, lot.is_short
                )
            else:
                self.realize(gain * closed, lt, day, lot.is_short)
            self.cash += (-1 if lot.is_short else 1) * price * closed
        self.book.remove_empty(asset)

    def open_position(self, asset, signed_shares, t):
        if abs(signed_shares) <= 1e-10:
            return
        day, price = self.ds.dates[t], self.ds.close[t, asset]
        lot = Lot(asset, abs(signed_shares), signed_shares < 0, price, day, day, abs(signed_shares))
        self.book.add(lot)
        self.cash -= signed_shares * price
        wash_on_open(self, lot, day)
        self.book.remove_empty(asset)
