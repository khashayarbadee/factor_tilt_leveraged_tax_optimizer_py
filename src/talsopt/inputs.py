"""Map the ledger and current market state to optimizer inputs."""

import numpy as np

from .model import benchmark_weights, borrow_vector, impact_q, kappa_vector
from .qp import QpInputs
from .tax import lot_tax_rate
from .wash import optimizer_flags


def build_qp_inputs(ds, cfg, ledger, t, nav, alpha, first=False, tie_breaker=1e-6):
    w0 = ledger.positions() * ds.close[t] / nav
    wb = benchmark_weights(ds, t)
    sig = np.sign(w0)
    e, tax, cost = cfg["exposure"], cfg["tax"], cfg["costs"]
    flags = np.array([optimizer_flags(ledger, i, ds.dates[t]) for i in range(ds.n)], dtype=bool)
    assets, values, rates = [], [], []
    for i in range(ds.n):
        for lot in ledger.book.lots(i):
            assets.append(i)
            values.append(lot.shares * ds.close[t, i] / nav)
            rates.append(
                lot_tax_rate(
                    lot,
                    ds.close[t, i],
                    ds.dates[t],
                    ledger.rates(t),
                    tax["investor_type"],
                    flags[i, 3],
                )
            )
    turnover = None if first and cfg["run"]["start_mode"] == "cash" else e["turnover_max"]
    return QpInputs(
        ds.X,
        ds.factor_var,
        ds.idio_vol**2,
        wb,
        w0,
        sig,
        alpha,
        cfg["run"]["rebalance_days"] / 252,
        cfg["risk"]["aversion"],
        tax["aversion"],
        kappa_vector(ds, cfg),
        impact_q(ds, cfg, nav, t),
        borrow_vector(ds, cfg),
        tie_breaker,
        np.array(assets, dtype=int),
        np.array(values),
        np.array(rates),
        np.maximum(np.maximum(e["max_pos_long"], 1.5 * wb), w0),
        np.maximum(e["max_pos_short"], -w0),
        e["participation_max"] * ds.adv_usd[t] / nav,
        e["long_max"],
        e["short_max"],
        e["net_min"],
        e["net_max"],
        e["beta_tol"],
        ds.sector,
        e["sector_active_max"],
        turnover,
        cost["financing_spread_annual"],
        flags[:, 0],
        flags[:, 1],
        flags[:, 2],
    )
