"""Two-stage lot-aware optimization and bounded risk-aversion retry."""

from dataclasses import dataclass, replace

import numpy as np

from .qp import QpResult, solve_qp

# Stage 2 restricts stage 1, so its objective cannot truly be lower. Allow for solver rounding.
BOUND_TOL = 1e-7


def _breaks_bound(second, first):
    return second.objective < first.objective - BOUND_TOL * max(1.0, abs(first.objective))


@dataclass
class RebalanceResult:
    status: str
    w: np.ndarray
    f1: float | None
    f2: float | None
    signs: np.ndarray
    qp: QpResult
    gamma_used: float
    ms1: float
    ms2: float
    warning: str = ""


def guess_signs(inp, stage1):
    closed = np.bincount(inp.lot_asset, weights=stage1.s, minlength=inp.n)
    loss = np.bincount(inp.lot_asset, weights=(inp.lot_T < 0), minlength=inp.n) > 0
    return np.where(loss, np.where(closed > stage1.a, 1, -1), 0)


def _once(inp, cfg, backend):
    solver = cfg["solver"]
    kw = {"backend": backend, "eps": solver["eps"], "max_iter": solver["max_iter"]}
    signs = np.zeros(inp.n, dtype=int)
    if inp.gamma_tax == 0:
        held = np.flatnonzero(inp.sig)
        compact = replace(
            inp, lot_asset=held, lot_v=np.abs(inp.w0[held]), lot_T=np.zeros(len(held))
        )
        q = solve_qp(compact, **kw)
        return RebalanceResult(
            "optimal" if q.ok else "failed_hold",
            q.w if q.ok else inp.w0.copy(),
            q.objective,
            None,
            signs,
            q,
            inp.gamma,
            q.solve_ms,
            0,
        )
    if not solver["two_stage"]:
        signs[inp.lot_asset[inp.lot_T < 0]] = 1
        q = solve_qp(inp, signs, **kw)
        return RebalanceResult(
            "optimal" if q.ok else "failed_hold",
            q.w if q.ok else inp.w0.copy(),
            None,
            q.objective,
            signs,
            q,
            inp.gamma,
            0,
            q.solve_ms,
        )
    first = solve_qp(inp, **kw)
    if not first.ok:
        return RebalanceResult(
            "failed_hold", inp.w0.copy(), None, None, signs, first, inp.gamma, first.solve_ms, 0
        )
    signs = guess_signs(inp, first)
    second = solve_qp(inp, signs, **kw)
    ms2 = second.solve_ms
    if not second.ok or _breaks_bound(second, first):
        closed = np.bincount(inp.lot_asset, weights=first.s, minlength=inp.n)
        signs[np.abs(closed - first.a) <= 1e-4] = 0
        second = solve_qp(inp, signs, **kw)
        ms2 += second.solve_ms
    if not second.ok or _breaks_bound(second, first):
        return RebalanceResult(
            "relaxed_fallback",
            first.w,
            first.objective,
            None,
            signs,
            first,
            inp.gamma,
            first.solve_ms,
            ms2,
            "Stage 2 failed or violated relaxation bound",
        )
    return RebalanceResult(
        "optimal",
        second.w,
        first.objective,
        second.objective,
        signs,
        second,
        inp.gamma,
        first.solve_ms,
        ms2,
    )


def holding_horizon(cfg, period_years):
    """Years of alpha, risk and borrow cost weighed against one-time trading cost and tax.

    Unset: one rebalance period. A year puts risk on the same footing as a tax paid or saved once.
    """
    years = cfg["risk"]["horizon_years"]
    return period_years if years is None else years


def te_limit(cfg):
    """Hard limit on the predicted tracking error of the held portfolio, or None."""
    if cfg["tilt"]["limit_te_at_target"]:
        return cfg["tilt"]["te_target"]
    return cfg["risk"]["te_limit"]


# Predicted tracking error this far above the limit counts as a month over the limit.
TE_LIMIT_SLACK = 1e-4


def tracking_error(inp, w):
    active = w - inp.wb
    y = inp.X.T @ active
    return float(np.sqrt(max(0, inp.sigma @ y**2 + inp.D @ active**2)))


# Said when the other limits could only be met by trading more than the turnover limit.
TURNOVER_LIFTED = "turnover limit lifted to bring the portfolio back inside its limits"


def optimize_rebalance(inp, cfg, backend="clarabel"):
    result = _once(inp, cfg, backend)
    lifted = False
    if result.status == "failed_hold" and inp.turnover_max is not None:
        # Holding would let a large book drift further every month until it could not return.
        free = replace(inp, turnover_max=None)
        retry = _once(free, cfg, backend)
        if retry.status != "failed_hold":
            retry.ms1 += result.ms1
            retry.ms2 += result.ms2
            inp, result, lifted = free, retry, True
    cap = cfg["risk"]["te_max"]
    for _ in range(6):
        if cap is None or tracking_error(inp, result.w) <= cap * (1 + 1e-6):
            break
        if result.status == "failed_hold":
            break
        inp = replace(inp, gamma=inp.gamma * 1.5)
        prev = result
        result = _once(inp, cfg, backend)
        result.ms1 += prev.ms1
        result.ms2 += prev.ms2
    if cap is not None and tracking_error(inp, result.w) > cap * (1 + 1e-6):
        result.warning = (result.warning + "; tracking-error cap not reached").strip("; ")
    if lifted:  # said on every path, so the lifted month is never silent
        result.warning = (result.warning + "; " + TURNOVER_LIFTED).strip("; ")
    return result
