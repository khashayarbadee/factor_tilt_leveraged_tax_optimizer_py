"""Sparse convex quadratic program in pre-trade NAV units."""

from dataclasses import dataclass
from time import perf_counter

import cvxpy as cp
import numpy as np
from scipy import sparse

# Cost per unit of NAV for missing a required book size. It is far above any trading cost,
# tax or risk trade-off, so the books are met whenever the other limits allow it.
BOOK_PENALTY = 10.0
# Cost per unit of NAV of a holding marked to be sold to free room for the other book.
EXIT_PENALTY = 5.0
# Cost per unit of tracking-error variance above the limit. Going from 6% to 6.5% costs 0.6 NAV,
# far above any tax or alpha trade-off, so the limit binds whenever the other limits allow it.
TE_LIMIT_PENALTY = 1000.0
# Cost per unit of signal exposure (net weight times standard deviations of the signal) away from a
# pinned exposure. Missing by 0.01 costs 0.1 NAV, far above any tax, cost or risk trade-off.
EXPOSURE_PENALTY = 10.0


@dataclass
class QpInputs:
    X: np.ndarray
    sigma: np.ndarray
    D: np.ndarray
    wb: np.ndarray
    w0: np.ndarray
    sig: np.ndarray
    alpha: np.ndarray
    delta: float
    gamma: float
    gamma_tax: float
    kappa: np.ndarray
    q: np.ndarray
    f: np.ndarray
    eps: float
    lot_asset: np.ndarray
    lot_v: np.ndarray
    lot_T: np.ndarray
    Ul: np.ndarray
    Us: np.ndarray
    cap: np.ndarray
    long_max: float
    short_max: float
    net_min: float
    net_max: float
    beta_tol: float
    sector: np.ndarray
    sector_active_max: float
    turnover_max: float | None
    fin_spread: float
    block_add: np.ndarray
    block_open_long: np.ndarray
    block_open_short: np.ndarray
    long_min: float = 0.0  # required book sizes; 0 leaves long_max/short_max as ceilings only
    short_min: float = 0.0
    exit_names: np.ndarray | None = None  # holdings to sell to make room for the other book
    te_limit: float | None = None  # hard limit on predicted tracking error; None = no limit
    # Standardized signal of each asset (zero off the index), and the active exposure to it to
    # hold (net weight times standard deviations of the signal); None = not pinned.
    exposure_signal: np.ndarray | None = None
    exposure_target: float | None = None
    exposure_at_least: bool = False  # True: the target is a floor, as in a factor-exposure range

    @property
    def n(self):
        return len(self.wb)

    @property
    def k(self):
        return len(self.sigma)


@dataclass
class QpResult:
    status: str
    objective: float | None = None
    w: np.ndarray | None = None
    g: np.ndarray | None = None
    a: np.ndarray | None = None
    p: np.ndarray | None = None
    m: np.ndarray | None = None
    s: np.ndarray | None = None
    y: np.ndarray | None = None
    solve_ms: float = 0.0
    n_vars: int = 0
    n_rows: int = 0
    max_violation: float = 0.0

    @property
    def ok(self):
        return self.status in ("optimal", "optimal_inaccurate") and self.w is not None


def violation(inp, w, g=None):
    active = w - inp.wb
    checks = [
        np.maximum(w, 0).sum() - inp.long_max,
        np.maximum(-w, 0).sum() - inp.short_max,
        inp.net_min - w.sum(),
        w.sum() - inp.net_max,
        abs(inp.X[:, 0] @ active) - inp.beta_tol,
        np.max(w - inp.Ul),
        np.max(-inp.Us - w),
        np.max(np.where(inp.sig > 0, -w, np.where(inp.sig < 0, w, 0))),
    ]
    checks.extend(
        abs(active[inp.sector == s].sum()) - inp.sector_active_max for s in np.unique(inp.sector)
    )
    gross = np.abs(w - inp.w0) if g is None else g
    checks.append(np.max(gross - inp.cap))
    if inp.turnover_max is not None:
        checks.append(0.5 * gross.sum() - inp.turnover_max)
    return float(max(0, *checks))


def variable_bounds(inp, signs):
    long, short, flat = inp.sig > 0, inp.sig < 0, inp.sig == 0
    return (
        np.where(long, 0, -inp.Us),
        np.where(short, 0, inp.Ul),
        np.where(~flat & ~inp.block_add & (signs != 1), inp.cap, 0),
        np.where(flat & ~inp.block_open_long, np.minimum(inp.Ul, inp.cap), 0),
        np.where(flat & ~inp.block_open_short, np.minimum(inp.Us, inp.cap), 0),
        np.where(signs[inp.lot_asset] == -1, 0, inp.lot_v),
    )


def solve_qp(inp: QpInputs, signs=None, backend="clarabel", eps=1e-8, max_iter=200000):
    if backend == "osqp":
        if inp.te_limit is not None:
            raise ValueError("A tracking-error limit needs the clarabel solver")
        if inp.exposure_target is not None:
            raise ValueError("A pinned signal exposure needs the clarabel solver")
        from .native_qp import solve_native

        return solve_native(inp, signs, eps, max_iter)
    start = perf_counter()
    n, k, L = inp.n, inp.k, len(inp.lot_v)
    signs = np.zeros(n, dtype=int) if signs is None else np.asarray(signs)
    w, g, y, a, p, m = (cp.Variable(size) for size in (n, n, k, n, n, n))
    s = cp.Variable(L) if L else None
    inc = sparse.csc_matrix((np.ones(L), (inp.lot_asset, np.arange(L))), shape=(n, L))
    closed = inc @ s if L else np.zeros(n)
    long = (inp.sig > 0).astype(float) @ w + cp.sum(p)
    short = -(inp.sig < 0).astype(float) @ w + cp.sum(m)
    lo_w, hi_w, hi_a, hi_p, hi_m, hi_s = variable_bounds(inp, signs)
    constraints = [
        y == inp.X.T @ (w - inp.wb),
        w - cp.multiply(inp.sig, a) + cp.multiply(inp.sig, closed) - p + m == inp.w0,
        g - a - closed - p - m == 0,
        long <= inp.long_max,
        short <= inp.short_max,
        cp.sum(w) >= inp.net_min,
        cp.sum(w) <= inp.net_max,
        y[0] >= -inp.beta_tol,
        y[0] <= inp.beta_tol,
        w >= lo_w,
        w <= hi_w,
        g >= 0,
        g <= inp.cap,
        a >= 0,
        a <= hi_a,
        p >= 0,
        p <= hi_p,
        m >= 0,
        m <= hi_m,
    ]
    for sector in np.unique(inp.sector):
        active = (inp.sector == sector).astype(float) @ (w - inp.wb)
        constraints.extend([active >= -inp.sector_active_max, active <= inp.sector_active_max])
    if inp.turnover_max is not None:
        constraints.append(0.5 * cp.sum(g) <= inp.turnover_max)
    required = inp.long_min > 0 or inp.short_min > 0
    objective = (
        -inp.delta * (inp.alpha @ (w - inp.wb))
        + 0.5 * inp.delta * inp.gamma * (inp.sigma @ cp.square(y) + inp.D @ cp.square(w - inp.wb))
        + inp.delta * ((inp.f * (inp.sig < 0)) @ (-w) + inp.f @ m)
        + inp.kappa @ g
        + 0.5 * inp.q @ cp.square(g)
        + inp.eps * (long + short)
    )
    if required:
        shortfall = cp.Variable(2, nonneg=True)
        constraints.extend(
            [long + shortfall[0] >= inp.long_min, short + shortfall[1] >= inp.short_min]
        )
        objective += BOOK_PENALTY * cp.sum(shortfall)
    if inp.exit_names is not None and inp.exit_names.any():
        objective += EXIT_PENALTY * ((inp.sig * inp.exit_names) @ w)
    if L:
        constraints.extend([s >= 0, s <= hi_s])
        objective += inp.gamma_tax * (inp.lot_T @ s)
    if inp.te_limit is not None:
        # Above the limit only when no portfolio inside it meets the other limits (for example a
        # leveraged book whose lowest reachable risk is above the target); then by as little as possible.
        over = cp.Variable(nonneg=True)
        variance = inp.sigma @ cp.square(y) + inp.D @ cp.square(w - inp.wb)
        constraints.append(variance <= inp.te_limit**2 + over)
        objective += TE_LIMIT_PENALTY * over
    pinned = inp.exposure_target is not None
    if pinned:
        # Held at the target unless the other limits (for example the turnover limit) prevent it;
        # then missed by as little as possible.
        miss = cp.Variable(2, nonneg=True)
        held = inp.exposure_signal @ (w - inp.wb) + miss[0]
        if inp.exposure_at_least:
            constraints.extend([held >= inp.exposure_target, miss[1] == 0])
        else:
            constraints.append(held - miss[1] == inp.exposure_target)
        objective += EXPOSURE_PENALTY * cp.sum(miss)
    if inp.fin_spread > 0:
        z = cp.Variable(nonneg=True)
        constraints.append(cp.sum(w) - z <= 1)
        objective += inp.delta * inp.fin_spread * z
    problem = cp.Problem(cp.Minimize(objective), constraints)
    if backend != "clarabel":
        raise ValueError(f"Unknown solver: {backend}")
    options = {
        "solver": cp.CLARABEL,
        "tol_gap_abs": eps,
        "tol_gap_rel": eps,
        "tol_feas": eps,
        "max_iter": min(max_iter, 500),
    }
    try:
        problem.solve(**options)
    except cp.error.SolverError:
        return QpResult("other", solve_ms=(perf_counter() - start) * 1000)
    limited = inp.te_limit is not None
    n_vars = 5 * n + k + L + int(inp.fin_spread > 0) + 2 * required + int(limited) + 2 * pinned
    n_rows = (
        k
        + 2 * n
        + 4
        + len(np.unique(inp.sector))
        + int(inp.turnover_max is not None)
        + int(inp.fin_spread > 0)
        + 2 * required
        + int(limited)
        + int(pinned)
        + n_vars
    )
    elapsed = (perf_counter() - start) * 1000
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        return QpResult(str(problem.status), solve_ms=elapsed, n_vars=n_vars, n_rows=n_rows)
    return QpResult(
        str(problem.status),
        float(problem.value),
        w.value,
        g.value,
        a.value,
        p.value,
        m.value,
        s.value if L else np.array([]),
        y.value,
        elapsed,
        n_vars,
        n_rows,
        violation(inp, w.value, g.value),
    )
