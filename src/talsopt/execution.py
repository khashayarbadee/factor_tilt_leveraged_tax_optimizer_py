"""Convert optimizer weights to net shares and enforce the NAV identity."""

import numpy as np

from .dates import iso_from_days
from .model import impact_q, kappa_vector


def execute(ledger, t, nav, weights, liquidate=False, costs=None):
    """Trade to `weights`. `costs` is (linear, impact) per asset when the data has its own."""
    ds = ledger.ds
    old = ledger.positions()
    w0 = old * ds.close[t] / nav
    target = np.array(weights, copy=True)
    target[(old > 0) & (target < 0)] = 0.0
    target[(old < 0) & (target > 0)] = 0.0
    # A solver returns tiny numbers where it means zero. Under a dollar (or a millionth
    # of NAV) is no position.
    target[np.abs(target) * nav < max(1.0, 1e-6 * nav)] = 0.0
    delta = (target - w0) * nav / ds.close[t]
    if not liquidate:
        delta[np.abs(delta * ds.close[t]) < 1] = 0
    # Sell out exactly: leftover cents would keep the stock on its old side for good.
    closing = (target == 0) & (old != 0)
    delta[closing] = -old[closing]
    alpha = np.sign(old)
    reducing = alpha * delta < 0
    if costs is None:
        costs = kappa_vector(ds, ledger.cfg), impact_q(ds, ledger.cfg, nav, t)
    kappa, q = costs
    rows = []
    total_cost = 0.0
    for i in list(np.flatnonzero(reducing)) + list(np.flatnonzero(~reducing & (delta != 0))):
        before = ledger.counters.values()
        if reducing[i]:
            shares = min(abs(delta[i]), abs(old[i]))
            ledger.close_position(i, shares, t)
            side = "cover" if old[i] < 0 else "sell"
            signed = shares if old[i] < 0 else -shares
        else:
            signed = delta[i]
            shares = abs(signed)
            ledger.open_position(i, signed, t)
            side = "buy" if signed > 0 else "short"
        dollars = abs(signed * ds.close[t, i])
        cost = kappa[i] * dollars + 0.5 * q[i] * dollars * dollars / nav
        ledger.cash -= cost
        ledger.counters.trading_cost += cost
        total_cost += cost
        change = ledger.counters.values() - before
        rows.append(
            [
                iso_from_days(ds.dates[t]),
                ds.asset_ids[i],
                side,
                dollars,
                shares,
                ds.close[t, i],
                cost,
                *np.maximum(change[:5], 0),
            ]
        )
    if abs(ledger.nav(t) - (nav - total_cost)) > 1e-6 * max(nav, 1):
        raise RuntimeError("Post-trade cash and market value do not reconcile")
    return rows, ledger.positions() * ds.close[t] / nav, total_cost
