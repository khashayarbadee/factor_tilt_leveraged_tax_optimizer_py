from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .dates import weekday


class DatasetError(ValueError):
    pass


@dataclass(frozen=True)
class LotInit:
    asset: int
    shares: float
    basis: float
    acquire_day: int


@dataclass
class Dataset:
    asset_ids: list[str]
    sector: np.ndarray
    shares_out: np.ndarray
    half_spread_bps: np.ndarray
    borrow_fee_annual: np.ndarray
    idio_vol: np.ndarray
    dates: np.ndarray
    close: np.ndarray
    dividend: np.ndarray
    adv_usd: np.ndarray
    signal_dates: np.ndarray
    signal_names: list[str]
    signals: np.ndarray  # signal date, asset, factor
    factor_names: list[str]
    factor_var: np.ndarray
    X: np.ndarray
    meta: dict = field(default_factory=dict)
    lots_init: list[LotInit] = field(default_factory=list)
    tax_schedule: dict = field(default_factory=dict)
    directory: Path | None = None

    @property
    def n(self):
        return len(self.asset_ids)

    @property
    def T(self):
        return len(self.dates)

    @property
    def k(self):
        return len(self.factor_names)


def validate_dataset(ds: Dataset) -> None:
    errors = []
    n, T, k, Ts = ds.n, ds.T, ds.k, len(ds.signal_dates)
    if not n or not T or not Ts or k < 2:
        errors.append("Empty data, signals or risk factors")
    if len(set(ds.asset_ids)) != n or any(
        not x or "," in x or '"' in x or "\n" in x for x in ds.asset_ids
    ):
        errors.append("Asset IDs must be unique, nonempty and unquoted")
    if not ds.signal_names or len(set(ds.signal_names)) != len(ds.signal_names):
        errors.append("Signal columns must be unique and nonempty")
    if ds.factor_names != ["market"] + [f"sector_{s}" for s in range(k - 1)]:
        errors.append("Risk factors must be market followed by ordered sectors")
    if (
        ds.sector.shape != (n,)
        or len(ds.sector)
        and (
            np.min(ds.sector) < 0
            or np.max(ds.sector) >= k - 1
            or not np.equal(ds.sector, np.floor(ds.sector)).all()
        )
    ):
        errors.append("Invalid sector IDs")
    fields = {
        "shares_out": ((n,), "positive"),
        "half_spread_bps": ((n,), "nonnegative"),
        "borrow_fee_annual": ((n,), "nonnegative"),
        "idio_vol": ((n,), "positive"),
        "close": ((T, n), "positive"),
        "dividend": ((T, n), "nonnegative"),
        "adv_usd": ((T, n), "positive"),
        "signals": ((Ts, n, len(ds.signal_names)), ""),
        "factor_var": ((k,), "nonnegative"),
        "X": ((n, k), ""),
    }
    for name, (shape, rule) in fields.items():
        arr = getattr(ds, name)
        if arr.shape != shape or not np.isfinite(arr).all():
            errors.append(f"{name}: invalid dimensions or nonfinite value")
        elif (rule == "positive" and np.any(arr <= 0)) or (
            rule == "nonnegative" and np.any(arr < 0)
        ):
            errors.append(f"{name}: violates {rule} requirement")
    for name, dates in (("prices", ds.dates), ("signals", ds.signal_dates)):
        if np.any(np.diff(dates) <= 0) or any(weekday(d) >= 5 for d in dates):
            errors.append(f"{name}: dates must increase and be business days")
    if T and Ts and ds.signal_dates[0] > ds.dates[0]:
        errors.append("No signal available on the first price date")
    for lot in ds.lots_init:
        if not (
            0 <= lot.asset < n
            and lot.shares != 0
            and lot.basis > 0
            and np.isfinite([lot.shares, lot.basis]).all()
        ):
            errors.append("Invalid initial lot")
    if ds.meta.get("schema_version") != 1:
        errors.append("Expected schema_version 1")
    if errors:
        raise DatasetError("\n".join(errors))
