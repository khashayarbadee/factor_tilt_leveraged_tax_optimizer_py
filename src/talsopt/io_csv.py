"""Version-one CSV adapter. The same panel contract is used by both engines."""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dates import days_from_iso, iso_from_days
from .schema import Dataset, DatasetError, LotInit, validate_dataset

ASSET = [
    "asset_id",
    "sector",
    "shares_out",
    "half_spread_bps",
    "borrow_fee_annual",
    "idio_vol_annual",
]
PRICE = ["date", "asset_id", "close", "dividend", "adv_usd"]
RISK = ["factor", "variance_annual"]
LOT = ["asset_id", "shares", "basis_price", "acquire_date"]
TAX = ["year", "st_rate", "lt_rate", "div_rate"]
REQUIRED = [
    "assets.csv",
    "prices.csv",
    "signals.csv",
    "risk_factors.csv",
    "risk_exposures.csv",
    "meta.json",
]


def _read(path, expected=None):
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            header = next(csv.reader(file))
        if len(set(header)) != len(header) or (expected is not None and header != expected):
            raise DatasetError(f"{path.name}: incorrect header")
        return pd.read_csv(path, dtype={"asset_id": str, "date": str}, keep_default_na=False)
    except (OSError, ValueError, StopIteration) as exc:
        raise DatasetError(f"{path.name}: {exc}") from exc


def _panel(frame, ids, values):
    dates = frame["date"].drop_duplicates().tolist()
    n = len(ids)
    if len(frame) != len(dates) * n:
        raise DatasetError("Panel is incomplete or contains duplicate rows")
    if not np.array_equal(frame["asset_id"].to_numpy(), np.tile(ids, len(dates))):
        raise DatasetError("Panel assets must appear exactly once in assets.csv order per date")
    if not np.array_equal(frame["date"].to_numpy(), np.repeat(dates, n)):
        raise DatasetError("Panel rows must be grouped by ascending date")
    return np.array([days_from_iso(d) for d in dates]), frame[values].to_numpy(dtype=float).reshape(
        len(dates), n, len(values)
    )


def read_tax_schedule(path):
    frame = _read(Path(path), TAX)
    result = {}
    for year, st, lt, div in frame.itertuples(index=False, name=None):
        rates = tuple(float(x) for x in (st, lt, div))
        if int(year) != float(year) or int(year) in result or not all(0 <= x <= 0.9 for x in rates):
            raise DatasetError("Invalid or duplicate tax schedule year/rate")
        result[int(year)] = rates
    return result


def load_dataset(directory) -> Dataset:
    path = Path(directory)
    missing = [name for name in REQUIRED if not (path / name).is_file()]
    if missing:
        raise DatasetError("Missing files: " + ", ".join(missing))
    try:
        a = _read(path / "assets.csv", ASSET)
        p = _read(path / "prices.csv", PRICE)
        s = _read(path / "signals.csv")
        risk = _read(path / "risk_factors.csv", RISK)
        ids = a["asset_id"].tolist()
        factor = risk["factor"].astype(str).tolist()
        x = _read(path / "risk_exposures.csv", ["asset_id"] + factor)
        if x["asset_id"].tolist() != ids:
            raise DatasetError("Risk exposure asset IDs differ from assets.csv")
        columns = list(s.columns[2:])
        if (
            list(s.columns[:2]) != ["date", "asset_id"]
            or not columns
            or any(not c.startswith("score_") or len(c) == 6 for c in columns)
        ):
            raise DatasetError("Invalid signal column names")
        dates, price = _panel(p, ids, PRICE[2:])
        signal_dates, signals = _panel(s, ids, columns)
        lots = []
        if (path / "lots_init.csv").is_file():
            for asset, shares, basis, day in _read(path / "lots_init.csv", LOT).itertuples(
                index=False, name=None
            ):
                lots.append(
                    LotInit(ids.index(asset), float(shares), float(basis), days_from_iso(day))
                )
        schedule = (
            read_tax_schedule(path / "tax_schedule.csv")
            if (path / "tax_schedule.csv").is_file()
            else {}
        )
        ds = Dataset(
            ids,
            a["sector"].to_numpy(dtype=float),
            *[a[c].to_numpy(dtype=float) for c in ASSET[2:]],
            dates,
            *[price[:, :, i] for i in range(3)],
            signal_dates,
            [c[6:] for c in columns],
            signals,
            factor,
            risk[RISK[1]].to_numpy(dtype=float),
            x[factor].to_numpy(dtype=float),
            json.loads((path / "meta.json").read_text(encoding="utf-8-sig")),
            lots,
            schedule,
            path,
        )
        validate_dataset(ds)
        ds.sector = ds.sector.astype(int)
        return ds
    except (ValueError, KeyError, TypeError) as exc:
        raise DatasetError(str(exc)) from exc


def _format(value):
    return format(float(value), ".12g") if isinstance(value, (float, np.floating)) else value


def _write(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows([_format(v) for v in row] for row in rows)


def write_dataset(ds: Dataset, directory) -> None:
    validate_dataset(ds)
    p = Path(directory)
    p.mkdir(parents=True, exist_ok=True)
    _write(
        p / "assets.csv",
        ASSET,
        zip(
            ds.asset_ids,
            ds.sector,
            ds.shares_out,
            ds.half_spread_bps,
            ds.borrow_fee_annual,
            ds.idio_vol,
        ),
    )
    _write(
        p / "prices.csv",
        PRICE,
        (
            (iso_from_days(day), asset, ds.close[t, i], ds.dividend[t, i], ds.adv_usd[t, i])
            for t, day in enumerate(ds.dates)
            for i, asset in enumerate(ds.asset_ids)
        ),
    )
    _write(
        p / "signals.csv",
        ["date", "asset_id"] + ["score_" + s for s in ds.signal_names],
        (
            (iso_from_days(day), asset, *ds.signals[t, i])
            for t, day in enumerate(ds.signal_dates)
            for i, asset in enumerate(ds.asset_ids)
        ),
    )
    _write(p / "risk_factors.csv", RISK, zip(ds.factor_names, ds.factor_var))
    _write(
        p / "risk_exposures.csv",
        ["asset_id"] + ds.factor_names,
        ((asset, *row) for asset, row in zip(ds.asset_ids, ds.X)),
    )
    if ds.lots_init:
        _write(
            p / "lots_init.csv",
            LOT,
            (
                (ds.asset_ids[l.asset], l.shares, l.basis, iso_from_days(l.acquire_day))
                for l in ds.lots_init
            ),
        )
    if ds.tax_schedule:
        _write(
            p / "tax_schedule.csv",
            TAX,
            ((year, *rates) for year, rates in sorted(ds.tax_schedule.items())),
        )
    (p / "meta.json").write_text(json.dumps(ds.meta, indent=2) + "\n", encoding="utf-8")
