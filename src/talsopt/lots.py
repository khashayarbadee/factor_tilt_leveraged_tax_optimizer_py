from dataclasses import dataclass, replace


@dataclass(eq=False)
class Lot:
    asset: int
    shares: float  # magnitude
    is_short: bool
    basis: float
    acquire_day: int
    trade_day: int
    capacity: float

    @property
    def signed_shares(self):
        return -self.shares if self.is_short else self.shares


class LotBook:
    def __init__(self, n):
        self.by_asset = [[] for _ in range(n)]

    def lots(self, asset):
        return self.by_asset[asset]

    def add(self, lot):
        if lot.shares <= 0:
            return
        items = self.lots(lot.asset)
        if items and items[0].is_short != lot.is_short:
            raise ValueError("An asset cannot have long and short lots simultaneously")
        items.append(lot)

    def position_shares(self, asset):
        return sum(lot.signed_shares for lot in self.lots(asset))

    def n_lots(self):
        return sum(map(len, self.by_asset))

    def split_replacement(self, lot, matched, loss_per_share, hold_days):
        # The original remains the part available for later matches.
        matched = min(matched, lot.capacity, lot.shares)
        part = replace(
            lot,
            shares=matched,
            basis=lot.basis + (-loss_per_share if lot.is_short else loss_per_share),
            acquire_day=lot.acquire_day - hold_days,
            capacity=0,
        )
        lot.shares -= matched
        lot.capacity = max(0, lot.capacity - matched)
        self.add(part)
        return part

    def remove_empty(self, asset):
        self.by_asset[asset] = [lot for lot in self.lots(asset) if lot.shares > 1e-10]
