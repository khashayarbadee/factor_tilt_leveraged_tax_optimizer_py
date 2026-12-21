"""First-date tilt scaling using the cost-free flat-portfolio QP."""

from copy import deepcopy
from dataclasses import replace

import numpy as np

from .inputs import build_qp_inputs
from .ledger import Ledger
from .model import alpha_vector
from .optimizer import tracking_error
from .qp import solve_qp


def calibrate_tilt(ds, cfg, t, backend="clarabel"):
    flat = deepcopy(cfg)
    flat["run"]["start_mode"] = "cash"
    ledger = Ledger(ds, flat, t)
    nav = flat["run"]["initial_nav"]
    q = build_qp_inputs(ds, flat, ledger, t, nav, alpha_vector(ds, cfg, t, 1), True, 0)
    zero = np.zeros(ds.n)
    # The ideal portfolio has no risk limit: the limit would hide how strong the tilt is.
    q = replace(q, gamma_tax=0, kappa=zero, q=zero, f=zero, fin_spread=0, te_limit=None)
    target = cfg["tilt"]["te_target"]

    def evaluate(m):
        probe = replace(q, alpha=q.alpha * m)
        r = solve_qp(
            probe, backend=backend, eps=cfg["solver"]["eps"], max_iter=cfg["solver"]["max_iter"]
        )
        if not r.ok:
            raise ValueError("Tilt calibration is infeasible under current constraints")
        return tracking_error(probe, r.w)

    lo, hi = 0.0, 1.0
    te_lo, te_hi = evaluate(lo), evaluate(hi)
    if target <= te_lo + 1e-4:
        return (
            lo,
            te_lo,
            "Target is below minimum feasible tracking error" if target < te_lo - 1e-4 else "",
        )
    for _ in range(8):
        if te_hi >= target:
            break
        hi *= 2
        te_hi = evaluate(hi)
    if te_hi < target:
        return hi, te_hi, "Target tracking error is unreachable under exposure limits"
    for _ in range(30):
        m = (lo + hi) / 2
        te = evaluate(m)
        if abs(te - target) <= 1e-4:
            break
        if te < target:
            lo = m
        else:
            hi = m
    return m, te, ""
