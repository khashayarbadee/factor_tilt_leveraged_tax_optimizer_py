"""Signal processing, benchmark, factor covariance and trading costs."""

import numpy as np


def standardize(x):
    x = np.asarray(x, dtype=float)
    sd = np.std(x)
    return (x - np.mean(x)) / sd if sd >= 1e-12 else np.zeros_like(x)


def composite_score(ds, cfg, t):
    row = np.searchsorted(ds.signal_dates, ds.dates[t], side="right") - 1
    weights = cfg["signal"]["factor_weights"]
    unknown = set(weights) - set(ds.signal_names)
    if unknown:
        raise ValueError(f"Unknown signals: {sorted(unknown)}")
    vector = np.array([weights.get(name, 0) for name in ds.signal_names])
    winsor = cfg["signal"]["winsor"]
    z = np.column_stack([standardize(col) for col in np.clip(ds.signals[row], -winsor, winsor).T])
    return standardize(z @ vector / vector.sum()) if vector.sum() else np.zeros(ds.n)


def alpha_vector(ds, cfg, t, multiplier):
    return multiplier * cfg["tilt"]["ic"] * ds.idio_vol * composite_score(ds, cfg, t)


def active_variance(ds, active):
    y = ds.X.T @ active
    return float(ds.factor_var @ (y * y) + (ds.idio_vol**2) @ (active * active))


def tracking_error(ds, w, wb):
    return np.sqrt(max(0, active_variance(ds, w - wb)))


def benchmark_weights(ds, t):
    market = ds.shares_out * ds.close[t]
    return market / market.sum()


def kappa_vector(ds, cfg):
    c = cfg["costs"]
    bps = c["spread_mult"] * ds.half_spread_bps + c["commission_bps"]
    return np.maximum(bps, c["min_cost_bps"]) / 10000


def impact_q(ds, cfg, nav, t):
    variance = ds.X**2 @ ds.factor_var + ds.idio_vol**2
    return cfg["costs"]["impact_coeff"] * np.sqrt(variance / 252) * nav / ds.adv_usd[t]


def borrow_vector(ds, cfg):
    c = cfg["costs"]
    return (
        ds.borrow_fee_annual
        if c["borrow_source"] == "asset"
        else np.full(ds.n, c["borrow_cost_annual"])
    )
